"""One emitted leaf per lane per round, including after a neighbor finishes."""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import jax
import numpy as np
from same_shape import close, equal

jax.config.update("jax_enable_x64", True)
directory = Path(sys.argv[1])
sys.path.insert(0, str(directory))
import bound


def value(name, x):
    if isinstance(x, dict):
        return tuple(value(k, v) for k, v in x.items())
    if name == "variates":
        return tuple(np.asarray(v) for v in x)
    return np.asarray(x)


lanes = json.loads((directory / "values.json").read_text())
data = bound.prepare_data(*(lanes[0]["inputs"][key] for key in bound.DATA))
initial = [tuple(value(k, lane["inputs"][k]) for k in bound.INPUTS) for lane in lanes]
state = dict(zip(bound.INPUTS, jax.tree.map(lambda *xs: np.stack(xs), *initial), strict=True))
step = jax.jit(jax.vmap(lambda *args: bound.transition(*args, **data)))
counts = [0] * len(lanes)
completed = [0] * len(lanes)
for _ in range(16):
    result = dict(zip(bound.OUTPUTS, step(*(state[k] for k in bound.INPUTS)), strict=True))
    for key in ("tree", "position", "logdensity", "gradient"):
        state[key + "0"] = result[key]
    state["column"] = state["column"] + result["done"]
    for i, lane in enumerate(lanes):
        expected = lane["expected"]
        j = completed[i]
        counts[i] += 1
        equal(result["n_states"][i], counts[i], err_msg="n_states")
        equal(result["done"][i], counts[i] == expected["gradient_counts"][j], err_msg="done")
        if result["done"][i]:
            for key, trace in (("position", "positions"), ("gradient", "gradients"),
                               ("logdensity", "logdensities"), ("acceptance_rate", "acceptance_rates"),
                               ("depth", "depths"), ("diverged", "divergences")):
                want = np.asarray(expected[trace])[..., j]
                close(result[key][i], want, rtol=1e-9, atol=1e-12, err_msg=key)
            counts[i] = 0
            completed[i] += 1

assert completed[0] == 1 and completed[1] > 1, completed
print(f"16 batched rounds, 32 leaves, completed {completed}, pending leaves {counts}")
