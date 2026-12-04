"""Fresh-process runner acceptance worker. All inputs are synthetic."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python")]
import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
from rkm_bundle import ExportBundle, FitJob
from rkm_fits import finalize_fit_diagnostics, run_fits
from rkm_storage import Store

parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path)
parser.add_argument("--kind", default="fixed_dense")
parser.add_argument("--dtype", default="Float64")
parser.add_argument("--resume", action="store_true")
parser.add_argument("--stop-round", type=int)
parser.add_argument("--before-commit", action="store_true")
parser.add_argument("--stop-before-sampled", action="store_true")
parser.add_argument("--stop-after-report", action="store_true")
parser.add_argument("--draws", type=int, default=35)
parser.add_argument("--batch-size", type=int, default=2)
parser.add_argument("--reverse", action="store_true")
args = parser.parse_args()
if args.stop_after_report:
    commit = Store.commit
    def stop_after_report(store, manifest):
        commit(store, manifest)
        if manifest.get("complete"):
            os._exit(75)  # The group was published, the sampled root was not updated.
    Store.commit = stop_after_report
    finalize_fit_diagnostics(args.output)
    raise AssertionError("expected a sampled group")

bundle = ExportBundle(ROOT / "test" / "generated" / "orchestration" / f"{args.kind}-{args.dtype}",
    kind=args.kind, chains=4, draws=args.draws, warmup=40, window_length=20,
    max_windows=3, min_completed=4, variance_cond_target=50, max_tree_depth=4)
jobs = [FitJob(f"fit-{i}", dict(shift=np.full(3, 0.7*i), scale=np.array([1.0, 2.0, 0.5])), 8201+i)
        for i in (1, 2)]
if args.reverse:
    jobs.reverse()
if args.stop_round is not None or args.stop_before_sampled:
    original = Store.commit
    def stop_after_commit(self, manifest):
        if args.stop_before_sampled and manifest.get("sampled"):
            os._exit(75)  # All rounds committed, but outcomes have not been published.
        stop = False
        if args.stop_round is not None and "checkpoint" in manifest:
            schema = manifest["checkpoint"]["schema"]
            rounds = next(e["name"] for e in schema["leaves"] if e["path"] == ".rounds")
            arrays = self.read_arrays(manifest["checkpoint"]["block"])
            stop = np.max(arrays[rounds]) >= args.stop_round
        if stop and args.before_commit:
            os._exit(75)  # Blocks exist, but the previous manifest still owns the run.
        original(self, manifest)
        if stop:
            os._exit(75)  # Simulated hard interruption after an atomic commit.
    Store.commit = stop_after_commit
result = run_fits(bundle, jobs, args.output, batch_size=args.batch_size, segment_draws=20,
                  resume=args.resume)
for fit_id, attempt in result["attempts"].items():
    fit = Store(args.output / attempt["group"]).manifest()["fits"][fit_id]
    admitted = sum(chain["status"] == "admitted" for chain in fit["outcomes"])
    assert attempt["quorum"] == {"admitted": admitted, "required": bundle.min_completed}
    assert attempt["status"] == ("complete" if admitted >= bundle.min_completed else "quorum_failed")
print("finalized", args.kind, args.dtype, args.output, flush=True)
