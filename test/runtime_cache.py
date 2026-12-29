"""Scalar and batched acceptance for the authored loop-cache regressions."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import importlib

import jax
import jax.numpy as jnp
import numpy as np
from same_shape import equal


def reference(name, x, step=1.0):
    tries, best, calls = 0, 0.0, []

    def value():
        z = x - step
        calls.append(z.copy())
        return np.sum(z * z)

    if name in ("a", "b"):
        while tries < 4:
            tries += 1
            step /= 2
            best = 0.0 if tries > 2 else value()
        if name == "b":
            best += value()
    elif name in ("c", "c_rewritten", "c_local", "own"):
        while tries < 6 and best < 0.5:
            if value() <= 1:
                best = 1.0
            else:
                step /= 2
                tries += 1
    elif name == "d":
        while tries < 6 and best < 0.5:
            best = best - 1 if tries > 1 else value()
            if best <= 1:
                best = 1.0
            else:
                step /= 2
                tries += 1
    else:
        best = value()
        while tries < 4:
            tries += 1
            if tries > 2:
                step /= 2
                best = value()
    return (step, tries, best), calls


sys.path.insert(0, sys.argv[1])
jax.config.update("jax_enable_x64", True)
if len(sys.argv) > 2 and sys.argv[2] == "overrides":
    override = importlib.import_module("override").bind(a=lambda x: x + 1, b=lambda x: 2 * x).transition
    joint = importlib.import_module("joint").bind(joint=lambda x: (x + 1, jnp.array([x, 2*x]))).transition
    ns = jnp.array([0, 1, 4, 0, 1, 4])
    changes = jnp.array([False, False, False, True, True, True])
    batched_override = jax.jit(jax.vmap(override, in_axes=(None, 0, None, 0, None, None)))
    batched_joint = jax.jit(jax.vmap(joint, in_axes=(None, 0, 0)))
    actual_override = batched_override(1.0, ns, 0, changes, 91.0, 77.0)
    actual_joint = batched_joint(1.0, ns, changes)
    for i, (n, change) in enumerate(zip(ns.tolist(), changes.tolist())):
        x = 3.0 if n > 0 and change else 1.0
        expected_override = (2 * (x + 1) if n > 0 and change else 77.0, x + 1)
        np.testing.assert_array_equal(jax.jit(override)(1.0, n, 0, change, 91.0, 77.0), expected_override)
        np.testing.assert_array_equal([v[i] for v in actual_override], expected_override)
        expected_joint = ((x + 1, np.array([x, 2*x])),)
        for result in (jax.jit(joint)(1.0, n, change), jax.tree.map(lambda v: v[i], actual_joint)):
            assert jax.tree.structure(result) == jax.tree.structure(expected_joint)
            for a, b in zip(jax.tree.leaves(result), jax.tree.leaves(expected_joint)):
                equal(a, b)
    print("runtime_cache: override and joint-cache scalar/vmap checks passed", flush=True)
    sys.exit(0)

positions = np.array([[1.0, 2.0], [4.0, 5.0], [0.1, 0.2]])
work = {}
for name in ("a", "b", "c", "d", "conditional", "rewritten", "c_rewritten", "c_local", "own"):
    module = importlib.import_module(name)
    calls = []

    def target(z):
        # Observe executed target calls, rather than Python trace-time calls.
        jax.debug.callback(lambda v: calls.append(np.array(v)), z, ordered=True)
        return jnp.sum(z * z)

    fn = module.bind(f=target).transition
    extra = (0.0,) if name == "c_rewritten" else ()
    run = jax.jit(fn)
    for x in positions:
        expected, expected_calls = reference(name, x)
        calls.clear()
        result = jax.block_until_ready(run(x, -np.ones(2), 1.0, 0, 0.0, *extra))
        jax.effects_barrier()
        np.testing.assert_allclose(result, expected, rtol=0, atol=1e-14)
        np.testing.assert_allclose(calls, expected_calls, rtol=0, atol=1e-14)

    calls.clear()
    batched = jax.jit(jax.vmap(fn, in_axes=(0, None, None, None, None) + (None,) * len(extra)))
    result = jax.block_until_ready(batched(positions, -np.ones(2), 1.0, 0, 0.0, *extra))
    jax.effects_barrier()
    expected = [reference(name, x)[0] for x in positions]
    np.testing.assert_allclose(np.array(result).T, expected, rtol=0, atol=1e-14)
    work[name] = len(calls)
    print(f"runtime_cache {name}: scalar values/call order and vmap values pass; "
          f"batched target calls={len(calls)}", flush=True)

# Both already-accepted spellings remain static; compare their emitted
# batched target work as well as the new fallback's measured counts above.
assert work["conditional"] == work["rewritten"], work
assert work["c"] <= work["c_rewritten"], work
print(f"runtime_cache: stopping-search fallback/workaround batched calls "
      f"{work['c']}/{work['c_rewritten']}; scalar call sequences agree", flush=True)
print("runtime_cache: all JAX checks passed", flush=True)
