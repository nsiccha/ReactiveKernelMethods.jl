"""Compile real fixed and adaptive BlackJAX transitions in both precisions."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import jax
import jax.numpy as jnp
import numpy as np
from rkm_blackjax import make_nuts, make_adaptive_nuts

jax.config.update("jax_enable_x64", True)


def factory(_):
    return lambda q: -jnp.sum(q*q) / 2


for caller_x64, dtype in ((True, jnp.float32), (True, jnp.float64), (False, jnp.float32)):
    with jax.enable_x64(caller_x64):
        q = jnp.asarray([0.1, -0.2, 0.3], dtype=dtype)
        control = jnp.empty(0, dtype=dtype)
        key = jax.random.key(81)
        fixed = make_nuts(factory, max_tree_depth=4)
        fixed_result = jax.jit(fixed)(key, q, dtype(.2), jnp.ones(3, dtype=dtype), control)
        jax.block_until_ready(fixed_result)
        assert fixed_result[1].dtype == dtype
        np.testing.assert_array_equal(fixed_result[2], -fixed_result[1])
        assert jax.config.jax_enable_x64 == caller_x64

        for diagonal in (True, False):
            binding = make_adaptive_nuts(factory, window_length=40, max_tree_depth=4,
                                        is_mass_matrix_diagonal=diagonal)
            metric = jnp.ones(3, dtype=dtype) if diagonal else jnp.eye(3, dtype=dtype)
            initial = binding["sampler_init"](key, q, control, 40, dtype(1), metric)
            assert jax.config.jax_enable_x64 == caller_x64

            def run(key, state):
                def step(carry, index):
                    out = binding["sampler_step"](carry[0], carry[1], control, True, index == 39)
                    return (out[0], out[1]), out[2]
                return jax.lax.scan(step, (key, state), jnp.arange(40))

            (next_key, warm), draws = jax.jit(run)(key, initial)
            jax.block_until_ready(warm)
            assert jax.tree.structure(initial) == jax.tree.structure(warm)
            assert [x.dtype for x in jax.tree.leaves(initial)] == [x.dtype for x in jax.tree.leaves(warm)]
            assert all(x.dtype == dtype for x in jax.tree.leaves(warm)
                       if jnp.issubdtype(x.dtype, jnp.floating))
            assert draws.shape == (40, 3) and np.isfinite(draws).all()
            assert int(warm.step) == 40
            frozen = jax.jit(binding["sampler_step"])(next_key, warm, control, False, False)[1]
            jax.block_until_ready(frozen)
            for before, after in zip(jax.tree.leaves(warm.adaptation), jax.tree.leaves(frozen.adaptation)):
                np.testing.assert_array_equal(before, after)
            assert int(frozen.step) == 40
            assert jax.config.jax_enable_x64 == caller_x64
            print("precision passed", caller_x64, dtype, "diagonal", diagonal, flush=True)
assert jax.config.jax_enable_x64
print("Compiled binding precision and caller configuration passed on", jax.default_backend())
