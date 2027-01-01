"""Compare the modules of test/arms_of_a_choice.jl with the values of plain Julia."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import importlib.util
import pathlib

import jax

jax.config.update("jax_enable_x64", True)

paths = sorted(pathlib.Path(sys.argv[1]).glob("*.py"))
assert paths, "no module to compare"
for path in paths:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    u, value = map(float, path.with_suffix(".txt").read_text().split())
    given = dict(x=0.0, u=u, w=[1.0, 2.0], A=[[1.0, 2.0]], B=[[3.0, 4.0]])
    given = {name: jax.numpy.asarray(entry) for name, entry in given.items()}
    data = {name: given[name] for name in getattr(module, "DATA", ())}
    prepared = module.prepare_data(**data) if data else {}
    (x,) = module.transition(*(given[name] for name in module.INPUTS), **prepared)
    assert float(x) == value, f"{path.stem}: {float(x)} in JAX, {value} in Julia"
