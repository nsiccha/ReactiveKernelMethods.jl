"""Run the JAX modules emitted from `resolved_procedure` in test/resolved_front_end.jl.

`cases.py` in the directory provides:
- `CASES`: tuples `(name, output_names, static_argnums, given, expected)` for each
  `on_route` procedure, verified both under `jax.jit` and under
  `jax.jit(checkify.checkify(...))`.
- `CHECKS`: tuples `(name, output_names, static_argnums, valid_given, valid_expected,
  invalid_given, expected_error)` for build-time size conditions lowered to
  `Procedures.Check`.
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import importlib

import jax
from jax.experimental import checkify
import numpy as np
from same_shape import close

sys.path.insert(0, sys.argv[1])
jax.config.update("jax_enable_x64", True)


def unpack(result, output_names, n_expected):
    if n_expected == 1:
        if isinstance(result, dict) and len(output_names) == 1 and output_names[0] in result:
            return (result[output_names[0]],)
        return (result,)
    if isinstance(result, dict):
        return tuple(result[k] for k in output_names)
    return tuple(result)


def compare(name, output_names, result, expected):
    got = unpack(result, output_names, len(expected))
    assert len(got) == len(expected), (name, len(got), len(expected))
    for label, actual, want in zip(output_names, got, expected):
        close(actual, want, rtol=1e-9, atol=1e-11, err_msg=f"{name}: {label}")


data = importlib.import_module("cases")

for name, output_names, static_argnums, given, expected in data.CASES:
    module = importlib.import_module(name)
    fn = getattr(module, name)
    jitted = jax.jit(fn, static_argnums=static_argnums)
    compare(name + " (jit)", output_names, jitted(*given), expected)
    checked = jax.jit(checkify.checkify(fn), static_argnums=static_argnums)
    err, res = checked(*given)
    err.throw()
    compare(name + " (checkify)", output_names, res, expected)

for name, output_names, static_argnums, valid_given, valid_expected, invalid_given, expected_error in data.CHECKS:
    module = importlib.import_module(name)
    fn = getattr(module, name)
    checked = jax.jit(checkify.checkify(fn), static_argnums=static_argnums)
    if valid_given is not None:
        err, res = checked(*valid_given)
        err.throw()
        compare(name + " (valid)", output_names, res, valid_expected)
    err, _ = checked(*invalid_given)
    try:
        err.throw()
    except Exception as exc:
        assert expected_error in str(exc), f"{name}: expected {expected_error!r} in {str(exc)!r}"
    else:
        raise AssertionError(f"{name}: expected checkify failure containing {expected_error!r}")

print(
    f"{len(data.CASES)} procedure JAX modules and {len(data.CHECKS)} entry-check modules "
    f"agree with the interpreter on {jax.devices()}"
)
