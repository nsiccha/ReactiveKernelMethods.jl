"""Run emitted sampler modules once on the CPU for `sampler_forms.jl`.

Usage: python sampler_forms.py spec.json results.json

Each row of the specification names an emitted module, the entry values of
its transition by name, and Python source that may define `bindings`, the
JAX functions of the module's black boxes. A row is called once as it is and
once under `jax.vmap` for `CHAINS` equal chains. Integer and Boolean scalars
are settings: every chain shares them. The numbers of a record, such as a
stream's key and counter, are values of a chain. Results return as nested
lists with floats written as text, so that infinities and NaN survive JSON.
"""
import importlib.util
import json
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

CHAINS = 2


def decode(x):
    kind = x["k"]
    if kind == "bool":
        return bool(x["v"])
    if kind == "int":
        return int(x["v"])
    if kind == "float":
        return float(x["v"])
    if kind == "tuple":
        return tuple(decode(v) for v in x["v"])
    if kind == "record":
        return {name: jnp.asarray(decode(v)) for name, v in x["v"].items()}
    values = [float(v) for v in x["v"]] if x["dtype"].startswith("float") else x["v"]
    return jnp.asarray(np.array(values, dtype=x["dtype"]).reshape(x["shape"]))


def encode(x):
    if isinstance(x, (tuple, list)):
        return {"k": "tuple", "v": [encode(v) for v in x]}
    if isinstance(x, dict):
        return {"k": "record", "v": {name: encode(v) for name, v in x.items()}}
    a = np.asarray(x)
    flat = a.reshape(-1)
    if a.dtype == np.bool_:
        values = [bool(v) for v in flat]
    elif np.issubdtype(a.dtype, np.integer):
        values = [int(v) for v in flat]
    else:
        values = [repr(float(v)) for v in flat]
    return {"k": "array", "dtype": str(a.dtype), "shape": list(a.shape), "v": values}


def describe(error):
    lines = str(error).strip().splitlines()
    return {"error": type(error).__name__ + ": " + (lines[0] if lines else "")}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def run(row):
    try:
        module = load(row["name"], row["module"])
        scope = {"jax": jax, "jnp": jnp}
        exec(row["python"], scope)
        bindings = scope.get("bindings", {})
        entry = module.bind(**bindings) if bindings else module
        inputs = {name: decode(value) for name, value in row["inputs"].items()}
        arguments = [inputs[name] for name in entry.INPUTS]
        outputs = list(entry.OUTPUTS)
    except Exception as error:
        return {"single": describe(error), "chains": describe(error)}
    result = {}
    try:
        values = entry.transition(*arguments)
        result["single"] = {"ok": dict(zip(outputs, map(encode, values), strict=True))}
    except Exception as error:
        result["single"] = describe(error)
    try:
        shared = [isinstance(a, (bool, int)) or not jax.tree.leaves(a) for a in arguments]
        axes = tuple(None if s else 0 for s in shared)
        stacked = [a if s else jax.tree.map(lambda leaf: jnp.stack([jnp.asarray(leaf)] * CHAINS), a)
                   for a, s in zip(arguments, shared)]
        values = jax.vmap(entry.transition, in_axes=axes)(*stacked)
        result["chains"] = {"ok": [
            dict(zip(outputs, (encode(jax.tree.map(lambda leaf: leaf[chain], v)) for v in values), strict=True))
            for chain in range(CHAINS)]}
    except Exception as error:
        result["chains"] = describe(error)
    return result


def main(specification, destination):
    with open(specification, encoding="utf-8") as file:
        spec = json.load(file)
    sys.path.insert(0, spec["python"])
    results = {row["name"]: run(row) for row in spec["rows"]}
    with open(destination, "w", encoding="utf-8") as file:
        json.dump(results, file)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
