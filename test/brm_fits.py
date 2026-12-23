"""Run the public BRM export through shared orchestration with static layout data."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import argparse
import json
import warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python")]
import jax
import jax.numpy as jnp
import numpy as np
from rkm_bundle import ExportBundle, FitJob
from rkm_fits import run_fits
from rkm_storage import Store

parser = argparse.ArgumentParser()
parser.add_argument("bundles", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
names = sorted(p.name for p in args.bundles.iterdir() if (p / "export.json").exists())
assert {"fixed_dense", "fixed_dense-Float32"} <= set(names), names
warnings.simplefilter("error", UserWarning)
for name in names:  # "<kind>" in Float64 and, where exported, "<kind>-Float32"
    kind = name.split("-")[0]
    # As in a process that only fits in Float32: JAX warns there about every
    # 64-bit array the package or an emitted module asks for by name.
    jax.config.update("jax_enable_x64", not name.endswith("-Float32"))
    b = ExportBundle(args.bundles / name, kind=kind, chains=2, draws=12, warmup=20, max_tree_depth=3)
    inputs = b.metadata["inputs"]
    changed = dict(inputs, y=(np.asarray(inputs["y"]) + 0.1).tolist())
    prepared = b.prepare(inputs)
    assert jax.tree.structure(prepared) == jax.tree.structure(b.prepare(changed))
    assert b.dtype == np.dtype("float32" if name.endswith("-Float32") else "float64")
    path = args.output / name
    ledger = run_fits(b, [FitJob("original", inputs, 30), FitJob("changed", changed, 31)],
                      path, batch_size=2, segment_draws=20)
    assert all(a["status"] == "complete" and a["diagnostics"].get("finite") is True
               for a in ledger["attempts"].values()), ledger["attempts"]
    assert len({a["group"] for a in ledger["attempts"].values()}) == 1
    store = Store(path / ledger["attempts"]["original"]["group"])
    for fit in store.manifest()["fits"].values():
        assert all(o["retained_draws"] == 12 for o in fit["outcomes"])
    block = store.read_arrays(store.manifest()["fits"]["original"]["traces"][0])
    assert block["draws"].dtype == b.dtype and block["log_density"].dtype == b.dtype
    # Named model values of the export are read from a stored draw for predictions.
    constrained = b.model.constrain(jnp.asarray(block["draws"][0, :, 0]), **prepared)
    for value in b.metadata.get("values", []):
        result = np.asarray(constrained[value])
        assert result.dtype == b.dtype and result.size and np.all(np.isfinite(result)), value
    print("BRM exported", name, "batched public inputs, retained all draws and read",
          b.metadata.get("values", []), flush=True)
