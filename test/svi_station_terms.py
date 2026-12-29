"""The Python side of test/svi_station_terms.jl.

THIS FILE HAS NOT RUN in this form. Its comparisons with the hand-written
Python ran on 22 December 2026 against the source text as ordinary Julia, with
stand-ins for the model and for BRM's kernels and with slopes by central
differences.

It holds two things.

- The host's part of a generated term (`host`) and one compiled call of a
  generated module (`runner`). The Julia side imports them for every run on
  JAX. The model supplies value and gradient: `jax.value_and_grad` of its
  densities and `jax.vjp` of its values (design/svi-source.md, point 3).
- As a script, the comparison of the generated terms with the hand-written
  centering, carried prior and station terms of python/rkm_svi.py on the toy
  bucket. Both sides call the same generated model (toy_model.py) and the same
  generated kernels of BRM (helpers.py). `_centering` and `_carried_density`
  are imported from the hand-written file. `unit_density`, `baseline` and the
  frozen `global_vg` are defined inside `_build` there, so their lines are
  taken from the file and compiled as they stand.

      python svi_station_terms.py <directory of the hand-written python/> <directory of toy.py>

Every comparison is within `ROUNDING` of the largest entry. Equal digits are no
condition of the port (design/svi-source.md, point 21). The hand-written
Python differentiates through the model, and the generated term asks the model
for its slope and adds the same contributions in another order, which
explains a difference of about 1e-12 on this bucket. A contribution that is
missing or wrong shows in the leading digits. Each line also prints the
largest difference and how many entries are equal to the last bit.
"""
import ast
import importlib.util
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True

import numpy as np
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

ROUNDING = 1e-9


# ---- the host's part, and one compiled call -------------------------------------

def host(model):
    """The four names that a generated term calls of the model, from the model's module.

    A generated module holds a record as a tuple in the order of its names, so
    the values and the weights of their slope are tuples in the order in which
    `model.constrain` returns them.
    """
    def model_values_slope(joint, weights):
        return jax.vjp(model.constrain, joint)[1](tuple(weights))[0]

    return dict(station_logdensity_slope=jax.value_and_grad(model.unit_log_density),
                global_logdensity_slope=jax.value_and_grad(model.global_log_density),
                model_values=model.constrain, model_values_slope=model_values_slope)


def runner(module, data):
    """A compiled call of a generated transition, with its data prepared once."""
    prepared = module.prepare_data(*(data[name] for name in module.DATA))
    transition = jax.jit(lambda *inputs: module.transition(*inputs, **prepared))
    return lambda inputs: transition(*(inputs[name] for name in module.INPUTS))


# ---- the comparison with the hand-written Python --------------------------------

def main(hand_written, directory):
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
    names = ("sd1", "L1", "s2a", "sd3", "mu", "sigma")

    class Model:
        """The toy model of the Julia side, as python/rkm_svi.py calls a model."""

        def constrain(self, joint, **prepared):
            return dict(zip(names, toy_model.constrain(joint)))

        def unit_log_density(self, point, owner, **partition):
            return toy_model.unit_log_density(point, owner)

    model = Model()

    def arrays(table):
        """A table of toy.py with its numbers as arrays; None and nested tables are kept."""
        if isinstance(table, dict):
            return {name: arrays(value) for name, value in table.items()}
        return None if table is None else jnp.asarray(table)

    # The lines of `_build` that cannot be imported.
    source = Path(hand_written, "rkm_svi.py").read_text()
    build = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "_build")

    def defined_in_build(name, namespace, containing=""):
        found = [n for n in ast.walk(build) if isinstance(n, ast.FunctionDef) and n.name == name
                 and containing in ast.get_source_segment(source, n)]
        assert len(found) == 1, f"{len(found)} definitions of {name} in _build"
        exec(compile(ast.Module(body=found, type_ignores=[]), "python/rkm_svi.py", "exec"), namespace)
        return namespace[name]

    def unit_density_of(metadata, carried):
        namespace = dict(jnp=jnp, metadata=metadata, base=base, gx=gx, ux=ux, model=model, labels=owners,
                         partition={}, carried=carried)
        if metadata is not None:
            # The call of `_build`: _centering(model, bound["prepared"], base, gx, metadata, bound["centering"], kernels).
            namespace["transform"] = rkm_svi._centering(model, {}, base, gx, metadata,
                                                        rkm_svi._centering_values(metadata), kernels)
        if carried is not None:
            namespace["previous_density"] = rkm_svi._carried_density(carried, kernels)
        return defined_in_build("unit_density", namespace)

    failed = []

    def check(name, got, expected, tolerance=ROUNDING):
        """Equal within `tolerance` of the largest entry of `expected`, and of 1 at least."""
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
    # `per_draw` is the derivative of `_build`, jax.value_and_grad(unit_density, argnums=(1, 0, 3)).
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
            check(f"{name}: value", value, case["value"], ROUNDING)
            check(f"{name}: slope in the point", point_slope, case["point_slope"], ROUNDING)
            check(f"{name}: slope in the globals", global_slope, case["global_slope"], ROUNDING)
            check(f"{name}: slope in the logits", logit_slope, case["logit_slope"], ROUNDING)
            # A read at an index out of range keeps its value and loses its
            # derivative in reverse mode only, so the hand-written reference is
            # itself checked: reverse mode against forward mode.
            check(f"{name}: the hand-written slope in the globals, reverse mode against forward mode",
                  jax.jacrev(lambda x: unit_density(x, z, case["unit"] + 1, logits))(g),
                  jax.jacfwd(lambda x: unit_density(x, z, case["unit"] + 1, logits))(g), ROUNDING)

    # One station at its design points, as `_build` maps them, and its baseline at its mean.
    unit_density = unit_density_of(toy.spec, arrays(toy.dense))
    per_station = jax.vmap(jax.value_and_grad(unit_density, argnums=(1, 0, 3)), (None, 1, None, None), out_axes=-1)
    finite_logits = jnp.asarray(toy.finite_logits)
    for unit, designs in enumerate(toy.designs):
        name = f"station {unit + 1} at its design points"
        values, (local, shared, control) = per_station(g, jnp.asarray(designs), unit + 1, finite_logits[:, unit])
        check(f"{name}: values", values, toy.design_values[unit], ROUNDING)
        check(f"{name}: slopes in the points", local, toy.design_point_slopes[unit], ROUNDING)
        check(f"{name}: slopes in the globals", shared, toy.design_global_slopes[unit], ROUNDING)
        check(f"{name}: slopes in the logits", control, toy.design_logit_slopes[unit], ROUNDING)

    baseline = defined_in_build("baseline", dict(jax=jax, kernels=kernels,
                                                   baseline_vg=jax.value_and_grad(unit_density, 1)))
    every_station = jnp.arange(1, finite_logits.shape[1] + 1)
    check("baselines", baseline(g, jnp.asarray(toy.means), every_station, finite_logits), toy.baselines, ROUNDING)

    global_vg = defined_in_build("global_vg", dict(kernels=kernels, frozen=arrays(toy.frozen)), 'frozen["mean"]')
    value, slope = global_vg(g)
    check("frozen global term: value", value, toy.frozen_value, ROUNDING)
    check("frozen global term: slope", slope, toy.frozen_slope, ROUNDING)

    print("ALL CHECKS AGAINST THE HAND-WRITTEN PYTHON PASSED" if not failed else f"FAILED: {len(failed)} checks")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
