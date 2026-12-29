"""A vector of draws as long as a `Float32` vector, from the emitted module `vectors`.

`random_draws.py` (JAX's 64-bit mode) and `random_draws_float32.py` (without
it) both call `check_vectors`: the two modes are two processes, and in each
the module must give the numbers compiled Julia gives.
"""
import importlib
import sys

sys.dont_write_bytecode = True

import jax
import jax.numpy as jnp
import numpy as np


def check_vectors(directory, D, integer, tolerance):
    """`rand(rng, length(x))` and `randn(rng, length(x))` for a `Float32` vector `x`.

    `integer` is the type of a stream's key and counter in this process. The
    uniform numbers have the bits of compiled Julia's (`julia_vectors.txt` in
    `directory`, which is on the import path), alone and in a batch, which is
    their definition. The normal numbers match to `tolerance`.
    """
    module = importlib.import_module("vectors")
    draw = jax.jit(module.transition)
    stream = lambda key: dict(key=jnp.asarray(key, integer), counter=jnp.asarray(0, integer))
    call = lambda key: draw(*(dict(x=np.zeros(D, np.float32), rng=stream(key))[n] for n in module.INPUTS))
    rows = [line.split() for line in open(f"{directory}/julia_vectors.txt")]
    keys = jnp.asarray([int(row[0]) for row in rows], integer)
    batch = dict(zip(module.OUTPUTS, jax.jit(jax.vmap(call))(keys), strict=True))
    for i, row in enumerate(rows):
        uniforms = np.array(row[1:1 + D], np.uint32).view(np.float32)
        normals = np.array(row[1 + D:], np.float64)
        out = dict(zip(module.OUTPUTS, call(int(row[0])), strict=True))
        for result in (out, {name: values[i] for name, values in batch.items() if name != "rng"}):
            assert result["uniforms"].dtype == result["normals"].dtype == jnp.float32, (
                result["uniforms"].dtype, result["normals"].dtype)
            np.testing.assert_array_equal(np.asarray(result["uniforms"]).view(np.uint32), uniforms.view(np.uint32),
                                          err_msg=f"uniforms, key {row[0]}")
            np.testing.assert_allclose(result["normals"], normals, rtol=tolerance, atol=tolerance,
                                       err_msg=f"normals, key {row[0]}")
        assert ((0 < uniforms) & (uniforms < 1)).all(), f"a uniform number lies inside (0, 1), key {row[0]}"
    mode = "JAX's 64-bit mode" if jax.config.jax_enable_x64 else "JAX's 32-bit mode"
    print(f"Float32 vectors of draws in {mode}: {len(rows) * D} uniform numbers have compiled Julia's bits, alone "
          "and in a batch, and as many normal numbers match to Float32 rounding.")
