"""Compare every quantity to Julia on the same draws and exercise manifest edge cases."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from same_shape import close

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from rkm_diagnostics import agreement, fit_diagnostics
from rkm_storage import Store
from rkm_trace import retained_trace


def report(samples, threshold=1.02):
    c, n, d = samples.shape
    return agreement(dict(draws=samples[:, :, :-1].reshape(c*n, d-1),
                          log_density=samples[:, :, -1].ravel(), chains=list(range(c)), lengths=[n]*c),
                     [f"x{i}" for i in range(d-1)], threshold)


directory = Path(sys.argv[1])
oracle = json.loads((directory / "oracle.json").read_text())
draws = np.fromfile(directory / "trace.bin").reshape(4, 1000, 4)
for index in range(4):
    # Duplicating the column into the density isolates the individual estimates.
    diag = report(draws[:, :, [index, index]])
    for metric, reference in (("max_rhat", "rhat"), ("min_bulk_ess", "bulk"), ("min_tail_ess", "tail")):
        close(diag[metric], oracle[reference][index], rtol=1e-6, err_msg=metric)
assert report(draws)["status"] == "disagree"
assert report(draws[:, :, :2])["status"] == "ok"
assert report(draws, report(draws)["max_rhat"])["status"] == "ok"
assert report(draws[:1])["status"] == report(draws[:, :3])["status"] == "unavailable"
assert report(np.ones((4, 10, 2)))["status"] == "unavailable"
stuck = np.broadcast_to(np.arange(4.)[:, None, None], (4, 10, 2))
assert report(stuck)["status"] == "disagree" and report(stuck)["max_rhat"] == "Infinity"
density_only = draws[:, :, [0, 2]]
assert report(density_only)["worst"]["max_rhat"] == {"quantity": "log_density"}
# A tied extreme on opposite sides of the packing boundary keeps the first
# global coordinate. An undefined coordinate in the final short block is named.
wide = np.repeat(draws[:, :, :1], 67, axis=2)
wide[:, :, [31, 32]] = draws[:, :, 2:3]
wide[:, :, 64] = 1
packed = report(wide)
assert packed["worst"]["max_rhat"] == {"coordinate": "x31"}
assert packed["undefined"]["max_rhat"] == dict(count=1, first={"coordinate": "x64"})

# The all-epoch finite check sees an excluded NaN. Divergences from a
# discarded epoch and an excluded chain never enter the retained total.
store = Store(directory / "blocks")


def block(start, epochs):
    q = np.ones((3, 1, 4))
    q[2, 0, 0] = np.nan
    return dict(draws=q, log_density=np.zeros((3,4)), divergent=np.array(
        [[start == 0]*4, [True, False, False, False], [True]*4]), count=[4]*3,
        start=[start]*3, epoch=epochs)


old = block(0, [0, 0, 0])
new = block(0, [1, 1, 0])
later = block(4, [1, 1, 0])
outcomes = [dict(status="admitted", restarts=1, retained_draws=8)]*2 + [
    dict(status="stuck_divergence", restarts=0)]
fit = dict(outcomes=outcomes, traces=[store.write_arrays(b) for b in (old, later, new)])
trace, finite, divergences = retained_trace(store, "sample", fit, diagnostics=True)
assert trace["lengths"] == [8, 8] and not finite and divergences == 6
assert trace["left_out"] == [dict(chain=2, status="stuck_divergence", draws=12, divergences=12, trace=None)]
bundle = SimpleNamespace(coordinates=["x"], settings={"rhat_threshold": 1.02})
assert fit_diagnostics(store, "sample", fit, bundle)["status"] == "nonfinite"
unequal = dict(chains=[0, 1], lengths=[4, 5], draws=draws.reshape(-1, 4)[:9, :1],
               log_density=draws.ravel()[:9])
assert agreement(unequal, ["x"], 1.02)["status"] == "unavailable"
print("Agreement, location/scale disagreement, strict threshold, short, constant, and epoch cases passed.")
