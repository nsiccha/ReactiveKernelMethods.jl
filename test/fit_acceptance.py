"""Fresh-process interrupted/uninterrupted acceptance of the shared runner."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python")]
import numpy as np
import treebars as tb
from rkm_fits import fit_ledger

parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path)
parser.add_argument("--kind", default="fixed_dense")
parser.add_argument("--dtype", default="Float64")
parser.add_argument("--extended", action="store_true")
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
environment = dict(os.environ)
environment.pop("KB_PROGRESS_FILE", None)
records = []


def worker(name, *extra, expected=0, script="fit_worker.py"):
    command = [sys.executable, str(ROOT / "test" / script), str(args.output / name),
               "--dtype", args.dtype]
    if script == "fit_worker.py":
        command += ["--kind", args.kind]
    command += list(extra)
    tb.update_progress(progress, f"{name}: {' '.join(extra) or script}")
    started = time.perf_counter()
    log = args.output / f"{len(records):02d}-{name}.log"
    with log.open("w") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=environment)
    records.append(dict(name=name, arguments=list(extra), exit=result.returncode,
                        seconds=time.perf_counter()-started, log=log.name))
    (args.output / "commands.json").write_text(json.dumps(records, indent=2))
    if result.returncode != expected:
        print(log.read_text()[-10000:], flush=True)
        raise AssertionError(f"{name}: exit {result.returncode}, expected {expected}")
    print("worker", name, extra, "exit", result.returncode, flush=True)


def manifest(name):
    root = args.output / name
    ledger = json.loads((root / "manifest.json").read_text())
    group = next(iter(ledger["attempts"].values()))["group"]
    return root / group, json.loads((root / group / "manifest.json").read_text())


def compare(name):
    left_dir, left = manifest("whole")
    right_dir, right = manifest(name)
    assert left["complete"] and right["complete"]
    assert len(left["compilations"]) == 1 and len(right["compilations"]) == 2
    assert all(set(c["graph_sha256"]) == {"initialize", "round", "judge"} and not c["reused"]
               for c in right["compilations"])
    assert left["ids"] == right["ids"] and left["fits"] == right["fits"], name
    assert left["checkpoint"]["schema"] == right["checkpoint"]["schema"], name
    with np.load(left_dir / left["checkpoint"]["block"]["file"], allow_pickle=False) as a:
        with np.load(right_dir / right["checkpoint"]["block"]["file"], allow_pickle=False) as b:
            assert a.files == b.files
            for leaf in a.files:
                np.testing.assert_array_equal(a[leaf], b[leaf], err_msg=f"{name}: {leaf}")
    for fit in right["fits"].values():
        diagnostics = fit["diagnostics"]
        assert diagnostics["finite"] and diagnostics["status"] in ("ok", "disagree", "unavailable")
        if diagnostics["max_rhat"] is not None:
            assert (diagnostics["status"] == "disagree") == (float(diagnostics["max_rhat"]) > 1.02)
        assert len(fit["outcomes"]) == 4
        epoch_counts = [dict() for _ in range(4)]
        for reference in fit["traces"]:
            with np.load(right_dir / reference["file"], allow_pickle=False) as block:
                for c, n in enumerate(block["count"]):
                    if n:
                        epoch = int(block["epoch"][c])
                        epoch_counts[c][epoch] = epoch_counts[c].get(epoch, 0) + int(n)
        for c, outcome in enumerate(fit["outcomes"]):
            assert sorted(epoch_counts[c]) == outcome["epochs_recorded"]
            assert epoch_counts[c].get(outcome["restarts"], 0) == outcome["retained_draws"]
            assert all(0 < n <= 35 for n in epoch_counts[c].values())
            assert sum(epoch_counts[c].values()) > 0  # Includes invalidated/excluded epochs.
        if args.kind == "fixed_dense":
            assert all(o["retained_draws"] == 35 and o["status"] == "admitted" for o in fit["outcomes"])
    print("exact restart and all-chain trace match", name, flush=True)


def check_pause(name, *, sampling):
    directory, saved = manifest(name)
    assert not saved["complete"], f"{name}: interruption must precede completion"
    # A hard stop leaves the root ledger pending; its reader reports the partial batch.
    assert all(a["status"] == "interrupted" for a in fit_ledger(args.output / name)["attempts"].values())
    for fit in saved["fits"].values():
        counts = np.zeros(4, dtype=np.int64)
        for reference in fit["traces"]:
            with np.load(directory / reference["file"], allow_pickle=False) as block:
                counts += block["count"]
        if sampling:
            assert np.all((counts > 0) & (counts < 35)), (name, counts)
        else:
            assert np.all(counts == 0), (name, counts)


with tb.with_progress("state", description=f"RKM restart acceptance: {args.kind} {args.dtype}",
                      snapshot=os.environ.get("KB_PROGRESS_FILE")) as progress:
    worker("whole")
    worker("warm", "--stop-round", "1", expected=75)
    check_pause("warm", sampling=False)
    worker("warm", "--resume", "--reverse")
    compare("warm")
    worker("sampling", "--stop-round", "3", expected=75)
    check_pause("sampling", sampling=True)
    worker("sampling", "--resume")
    compare("sampling")
    worker("last-round", "--stop-before-sampled", expected=75)
    worker("last-round", "--resume")
    compare("last-round")
    if args.extended:
        worker("tail", "--stop-round", "3", "--before-commit", expected=75)
        worker("tail", "--resume")
        compare("tail")
        if args.kind == "fixed_dense":
            worker("tuned", "--stop-round", "2", expected=75)
            worker("tuned", script="check_fixed_baseline.py")
        # A changed count cannot silently extend/reinterpret an exact resume.
        worker("whole", "--resume", "--draws", "36", expected=1)
        errors = list((args.output / "whole").glob("error-*.json"))
        assert any("identity mismatch" in json.loads(e.read_text())["message"] for e in errors)
    (args.output / "passed.json").write_text(json.dumps(dict(kind=args.kind, dtype=args.dtype,
        extended=args.extended, checks="fresh process, all carry leaves, all traces, reordered jobs",
        records=records), indent=2))
print("Fresh-process acceptance passed", args.kind, args.dtype, flush=True)
