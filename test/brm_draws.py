"""Fit an exported BRM method and write its admitted draws.

Usage: python test/brm_draws.py <export of export_brm_method> <new output folder> <chains> <draws> <seed>

Run by test/brm_export.jl, which holds the draws in distribution against the
model's known posterior (test/brm_draws.jl says how). The fit goes through
`rkm_fits.run_fits` with the export's own inputs, and is read back with
`admitted_draws`: the model's coordinates, the admitted chains one after
another. A `fixed_dense` export is given its number of draws here. A
`warmuphmc` export carries it, and it must be the one asked for.

Two settings are not a `warmuphmc` bundle's defaults. Every chain must
complete (`min_completed=chains`): a smaller quorum admits the chains that
finish first, and that selection can bias the draws, as `rkm_fits` warns. And
the chains start at the export's start (`init="start"`): the initialisation by
Pathfinder is not what this test holds.

Writes `draws.json` into the output folder: `draws` (draws × coordinates),
`chains` and `lengths` of the admitted chains, every chain's `statuses`, the
batch's `rounds` and its `timing` in seconds.

`rkm_fits` imports `treebars`: put the `python` directory of Treebars.jl on
`PYTHONPATH`.
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import json
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "python")]

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np

from rkm_bundle import ExportBundle, FitJob, WarmupHMCBundle
from rkm_fits import admitted_draws, run_fits
from rkm_storage import Store

directory, output = Path(sys.argv[1]), Path(sys.argv[2])
chains, draws, seed = (int(v) for v in sys.argv[3:6])
kind = json.loads((directory / "export.json").read_text())["kind"]
if kind == "fixed_dense":
    bundle = ExportBundle(directory, kind=kind, chains=chains, draws=draws)
    # A round is a thousand evaluations of every chain, with room for as many draws.
    segment_draws = 1000
else:
    bundle = WarmupHMCBundle(directory, chains=chains, min_completed=chains, init="start")
    exported = bundle.metadata["settings"]["n_draws"]
    assert exported == draws, f"the export has {exported} draws a chain; the test asks for {draws}"
    segment_draws = bundle.segment_length
job = FitJob("draws", bundle.metadata["inputs"], seed)
ledger = run_fits(bundle, [job], output / "fit", batch_size=1, segment_draws=segment_draws)
attempt = ledger["attempts"][job.fit_id]
# Each chain's outcome before anything is asked of the fit: where the quorum
# leaves a chain out, the log says which chain and in what state.
REPORTED = ("chain", "status", "phase", "retained_draws", "step_size", "sampling_divergences", "control",
            "centering_updates")
outcomes = []
# A job that is refused before its batch has no group; the assertion below then prints why.
if "group" in attempt and (output / "fit" / attempt["group"] / "manifest.json").exists():
    outcomes = [{name: outcome[name] for name in REPORTED if name in outcome}
                for outcome in Store(output / "fit" / attempt["group"]).manifest()["fits"][job.fit_id]["outcomes"]]
for outcome in outcomes:
    print(f"{kind}: " + ", ".join(f"{name} {value}" for name, value in outcome.items()), flush=True)
assert attempt["status"] == "complete", attempt
fit = admitted_draws(output / "fit", job.fit_id)
manifest = Store(output / "fit" / attempt["group"]).manifest()
sampled = np.asarray(fit["draws"])
assert sampled.shape == (sum(fit["lengths"]), len(bundle.coordinates)) and np.all(np.isfinite(sampled))
record = dict(kind=kind, names=list(bundle.coordinates), draws=sampled.tolist(),
              chains=[int(c) for c in fit["chains"]], lengths=[int(n) for n in fit["lengths"]],
              statuses=[o.get("status") for o in fit["outcomes"]], outcomes=outcomes,
              rounds=int(manifest["rounds"]),
              timing={k: round(float(v), 2) for k, v in fit["batch_timing"].items()})
(output / "draws.json").write_text(json.dumps(record))
print(f"{kind}: {len(record['chains'])} of {chains} chains admitted with {record['lengths']} draws in "
      f"{record['rounds']} rounds; seconds {record['timing']}", flush=True)
