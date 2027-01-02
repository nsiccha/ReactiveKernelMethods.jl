"""Transitions that meet, or begin at, a log density of +Inf, NaN or -Inf, against the values of the interpreter.

All of them run as the lanes of one batch, as the chains of a fit do: there a branch becomes a selection, and a lane at a
state without a density must leave the others as they are.
"""
import json
import sys
from pathlib import Path

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import jax
import numpy as np
from same_shape import close

sys.path[:0] = [sys.argv[1], str(Path(__file__).resolve().parents[1] / "python")]
jax.config.update("jax_enable_x64", True)
import emitted
from rkm_nuts import bind_nuts

cases = json.loads((Path(sys.argv[1]) / "cases.json").read_text())
step = bind_nuts(emitted, max_depth=cases["max_depth"])
named = ("key", "position", "logdensity", "gradient", "step_size", "inverse_mass", "control")
lanes = [tuple(tuple(map(np.asarray, lane[n])) if n == "key" else np.asarray(lane[n]) for n in named)
         for lane in cases["inputs"]]
batch = jax.tree.map(lambda *leaves: np.stack(leaves), *lanes)
result = jax.jit(jax.vmap(step))(*batch)
for quantity in cases["expected"][0]:
    for lane, expected in enumerate(cases["expected"]):
        close(result[quantity][lane], np.asarray(expected[quantity]), rtol=1e-12, atol=1e-12,
              err_msg=f"lane {lane} {quantity}")
print(f"{len(lanes)} transitions in one batch, {int(np.sum(result['diverged']))} divergent")
