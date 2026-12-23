"""The Python side of test/svi_station_terms.jl: the hand-written centering,
carried prior and station terms of GPU SVI on the toy bucket, compared bit for
bit with the values that the generated JAX of the source text gives.

THIS FILE HAS NOT RUN in this form. Its comparisons ran on 22 December 2026
against the source text as ordinary Julia, with stand-ins for the model and for
BRM's kernels and with slopes by central differences. Here both sides call the
same generated model (toy_model.py) and the same generated kernels of BRM
(helpers.py), and the slopes are compared with those of the generated terms.

`_centering` and `_carried_density` are imported from the hand-written
python/rkm_svi.py. `unit_density`, `station_terms`, `baseline` and the frozen
`global_vg` are defined inside `_build` there, so their lines are taken from
the file and compiled as they stand.

    python svi_station_terms.py <directory of the hand-written python/> <directory of toy.py>
"""
import ast
import importlib.util
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

hand_written, directory = sys.argv[1], sys.argv[2]
sys.path.insert(0, hand_written)
import rkm_svi


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(directory, name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


toy = SimpleNamespace(**runpy.run_path(str(Path(directory, "toy.py"))))
toy_model, kernels = load("toy_model"), load("helpers")
base, gx, ux, owners, g = (jnp.asarray(v) for v in (toy.base, toy.gx, toy.ux, toy.owners, toy.g))
NAMES = ("sd1", "L1", "s2a", "sd3", "mu", "sigma")


class Model:
    """The toy model of the Julia side, as python/rkm_svi.py calls a model."""

    def constrain(self, joint, **prepared):
        return dict(zip(NAMES, toy_model.constrain(joint)))

    def unit_log_density(self, point, owner, **partition):
        return toy_model.unit_log_density(point, owner)


model = Model()


def arrays(table):
    """A table of toy.py with its numbers as arrays; structure (None, nested tables) is kept."""
    if isinstance(table, dict):
        return {name: arrays(value) for name, value in table.items()}
    return None if table is None else jnp.asarray(table)


# ---- the lines of `_build` that cannot be imported ----------------------------
source = Path(hand_written, "rkm_svi.py").read_text()
build = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "_build")


def defined_in_build(name, namespace, containing=""):
    found = [n for n in ast.walk(build) if isinstance(n, ast.FunctionDef) and n.name == name
             and containing in ast.get_source_segment(source, n)]
    assert len(found) == 1, f"{len(found)} definitions of {name} in _build"
    exec(compile(ast.Module(body=found, type_ignores=[]), "python/rkm_svi.py", "exec"), namespace)
    return namespace[name]


def centering_of(spec):
    # The call of `_build`: _centering(model, bound["prepared"], base, gx, metadata, bound["centering"], kernels).
    return rkm_svi._centering(model, {}, base, gx, spec, rkm_svi._centering_values(spec), kernels)


def unit_density_of(metadata, carried):
    namespace = dict(jnp=jnp, metadata=metadata, base=base, gx=gx, ux=ux, model=model, labels=owners, partition={},
                     carried=carried)
    if metadata is not None:
        namespace["transform"] = centering_of(metadata)
    if carried is not None:
        namespace["previous_density"] = rkm_svi._carried_density(carried, kernels)
    return defined_in_build("unit_density", namespace)


# ---- the comparison -----------------------------------------------------------
failed = []


def check(name, got, expected, tolerance=0.0):
    """Equal to the last bit unless a tolerance is given. A tolerance needs its reason on the port's todo."""
    got, expected = np.asarray(got, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    if got.shape != expected.shape:
        failed.append(name)
        print(f"{name:<86}FAILED   shape {got.shape} against {expected.shape}")
        return
    same = (got == expected) | (np.isnan(got) & np.isnan(expected))
    error = float(np.max(np.where(same, 0., np.abs(got - expected)), initial=0.))
    ok = error <= tolerance * max(1., float(np.max(np.abs(expected[np.isfinite(expected)]), initial=0.)))
    ok or failed.append(name)
    print(f"{name:<86}{'ok' if ok else 'FAILED'}   largest difference {error:.1e}, "
          f"{int(np.sum(same))} of {expected.size} equal to the last bit")


# Pieces 6, 7 and 8 in one function: the term of a station and its three slopes.
# `per_draw` is the derivative of `_build`, `jax.value_and_grad(unit_density, argnums=(1, 0, 3))`.
for label, metadata, carried, cases in (
        ("centering and carried prior", toy.spec, arrays(toy.dense), toy.terms_centered_carried),
        ("centering alone", toy.spec, None, toy.terms_centered),
        ("carried prior alone", None, arrays(toy.dense), toy.terms_carried)):
    unit_density = unit_density_of(metadata, carried)
    per_draw = jax.value_and_grad(unit_density, argnums=(1, 0, 3))
    for case in cases:
        name = f"station term ({label}), station {case['unit'] + 1}"
        z, logits = jnp.asarray(case["z"]), jnp.asarray(case["logits"], dtype=jnp.float64)
        value, (point_slope, global_slope, logit_slope) = per_draw(g, z, case["unit"] + 1, logits)
        check(f"{name}: value", value, case["value"])
        check(f"{name}: slope in the point", point_slope, case["point_slope"])
        check(f"{name}: slope in the globals", global_slope, case["global_slope"])
        check(f"{name}: slope in the logits", logit_slope, case["logit_slope"])
        # A read at an index out of range keeps its value and loses its
        # derivative in reverse mode only, so the hand-written reference is
        # itself checked: reverse mode against forward mode, to rounding.
        check(f"{name}: the hand-written slope in the globals, reverse mode against forward mode",
              jax.jacrev(lambda x: unit_density(x, z, case["unit"] + 1, logits))(g),
              jax.jacfwd(lambda x: unit_density(x, z, case["unit"] + 1, logits))(g), 1e-12)

# The terms of a batch: the stations one after another, the design points of a station together.
unit_density = unit_density_of(toy.spec, arrays(toy.dense))
per_station = jax.vmap(jax.value_and_grad(unit_density, argnums=(1, 0, 3)), (None, 1, None, None), out_axes=-1)
station_terms = defined_in_build("station_terms", dict(jnp=jnp, jax=jax, per_station=per_station, sweep=False,
                                                         newton=None, metadata=toy.spec))
batch, logits = jnp.asarray(toy.batch), jnp.asarray(toy.batch_logits)
values, local, shared, control = station_terms(g, jnp.asarray(toy.designs), batch, logits)
check("terms of a batch: values", values, toy.batch_values)
check("terms of a batch: slopes in the points", local, toy.batch_point_slopes)
check("terms of a batch: slopes in the globals", shared, toy.batch_global_slopes)
check("terms of a batch: slopes in the logits", control, toy.batch_logit_slopes)

baseline = defined_in_build("baseline", dict(jax=jax, kernels=kernels,
                                               baseline_vg=jax.value_and_grad(unit_density, 1)))
check("baselines of a batch", baseline(g, jnp.asarray(toy.means), batch, logits), toy.baselines)

global_vg = defined_in_build("global_vg", dict(kernels=kernels, frozen=arrays(toy.frozen)), 'frozen["mean"]')
value, slope = global_vg(g)
check("frozen global term: value", value, toy.frozen_value)
check("frozen global term: slope", slope, toy.frozen_slope)

print("ALL CHECKS AGAINST THE HAND-WRITTEN PYTHON PASSED" if not failed else f"FAILED: {len(failed)} checks")
sys.exit(1 if failed else 0)
