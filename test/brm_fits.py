"""Run the public BRM export through shared orchestration with static layout data."""
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python")]
import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
from rkm_bundle import ExportBundle, FitJob
from rkm_fits import run_fits
from rkm_storage import Store

parser = argparse.ArgumentParser()
parser.add_argument("bundles", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
for kind in ("fixed_dense", "centering"):
    b = ExportBundle(args.bundles / kind, kind=kind, chains=2, draws=12, warmup=20,
        window_length=20, max_windows=2, min_completed=2, variance_cond_target=1000,
        thresholds=(float("inf"), 1, float("inf")), max_tree_depth=3)
    inputs = b.metadata["inputs"]
    changed = dict(inputs, y=(np.asarray(inputs["y"]) + 0.1).tolist())
    prepared = b.prepare(inputs)
    assert jax.tree.structure(prepared) == jax.tree.structure(b.prepare(changed))
    path = args.output / kind
    ledger = run_fits(b, [FitJob("original", inputs, 30), FitJob("changed", changed, 31)],
                      path, batch_size=2, segment_draws=20)
    assert all(a["status"] == "complete" and a["diagnostics"]["status"] == "ok"
               for a in ledger["attempts"].values()), ledger["attempts"]
    assert len({a["group"] for a in ledger["attempts"].values()}) == 1
    store = Store(path / ledger["attempts"]["original"]["group"])
    for fit in store.manifest()["fits"].values():
        assert all(o["retained_draws"] == 12 for o in fit["outcomes"])
    print("BRM exported", kind, "batched public inputs and retained all draws", flush=True)
