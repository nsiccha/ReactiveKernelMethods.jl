"""Markdown tables from the receipts of batched_jax.py, panel_jax.py and warmup_round_jax.py.

Usage: python3 jax_summary.py <directory of receipts>
"""
import json
from pathlib import Path
import statistics
import sys

sys.dont_write_bytecode = True

from summary import interval


def cell(values, scale=1.0, digits=2):
    median, low, high = interval([scale * v for v in values])
    return f"{median:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def name(factory):
    return "RKM" if "reactive" in factory else "BlackJAX"


def batched(directory):
    files = sorted(directory.glob("batched_*.json"))
    if not files:
        return
    print("### One transition of all chains (ms per call, median [95% interval])\n")
    print("| Receipt | Arm | Wall ms | Process CPU ms | Leapfrog steps per call | Largest difference from BlackJAX |")
    print("|---|---|---:|---:|---:|---:|")
    ratios = []
    for file in files:
        receipt = json.loads(file.read_text())
        arms = receipt["arms"]
        for arm in arms:
            calls = arm["calls"][1:]  # the first timed call of an arm follows another arm's compile
            print(f"| {file.stem} | {name(arm['factory'])} | {cell([c['seconds'] for c in calls], 1e3)} "
                  f"| {cell([c['process_cpu_seconds'] for c in calls], 1e3)} "
                  f"| {statistics.mean(c['steps'] for c in calls):.0f} | {arm['largest_difference_from_first_arm']:.1e} |")
        if len(arms) == 2:
            pairs = [b["seconds"] / a["seconds"] for a, b in zip(arms[0]["calls"][1:], arms[1]["calls"][1:])]
            cpu = [b["process_cpu_seconds"] / a["process_cpu_seconds"]
                   for a, b in zip(arms[0]["calls"][1:], arms[1]["calls"][1:])]
            ratios.append((file.stem, cell(pairs), cell(cpu), receipt["environment"]))
    print("\n| Receipt | RKM / BlackJAX wall time, paired by call | RKM / BlackJAX process CPU time | Device | Load |")
    print("|---|---:|---:|---|---|")
    for stem, wall, cpu, environment in ratios:
        print(f"| {stem} | {wall} | {cpu} | {environment['device']} | {environment['load_at_start'][0]:.1f} |")


def cold(directory):
    files = sorted(directory.glob("cold_*.json"))
    if not files:
        return
    print("\n### A fresh process to the end of a first transition (seconds)\n")
    print("| Receipt | Import | Trace and lower | Compile | First call | Second call |")
    print("|---|---:|---:|---:|---:|---:|")
    for file in files:
        receipt = json.loads(file.read_text())
        arm = receipt["arms"][0]
        print(f"| {file.stem} | {receipt['import_seconds']:.2f} | {arm['trace_and_lower_seconds']:.2f} "
              f"| {arm['compile_seconds']:.2f} | {arm['first_call_seconds']:.3f} | {arm['calls'][0]['seconds']:.3f} |")


def warmup(directory):
    files = sorted(directory.glob("warmup_*.json"))
    if not files:
        return
    print("\n### A fresh process to the end of a first warm-up call (seconds)\n")
    print("| Receipt | Import | Module and states | Trace and lower | Compile | First call | Second call | Gradient evaluations in the first call |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for file in files:
        r = json.loads(file.read_text())
        print(f"| {file.stem} | {r['import_seconds']:.2f} | {r['module_and_state_seconds']:.2f} "
              f"| {r['trace_and_lower_seconds']:.2f} | {r['compile_seconds']:.2f} | {r['first_call_seconds']:.3f} "
              f"| {r['second_call']['seconds']:.3f} | {r['evaluations_after_first']} |")


def panel(directory):
    for metric in ("diagonal", "dense"):
        reference = directory / f"panel_{metric}_blackjax.json"
        candidate = directory / f"panel_{metric}_rkm.json"
        if not (reference.exists() and candidate.exists()):
            continue
        a, b = json.loads(reference.read_text()), json.loads(candidate.read_text())
        print(f"\n### Harness panel, one chain, {metric} metric\n")
        print("| Arm | µs per leapfrog step | Steps per transition | Trace and lower s | Compile s | First call s |")
        print("|---|---:|---:|---:|---:|---:|")
        for label, r in (("BlackJAX", a), ("RKM", b)):
            rows = r["samples"]
            steps = sum(x["steps"] for x in rows) / sum(x["transitions"] for x in rows)
            print(f"| {label} | {cell([x['seconds'] / x['steps'] for x in rows], 1e6)} | {steps:.1f} "
                  f"| {r['trace_and_lower_seconds']:.2f} | {r['compile_seconds']:.2f} | {r['first_call_seconds']:.3f} |")
        by_seed = {x["seed"]: x for x in a["samples"]}
        ratio = [(x["steps"] / x["seconds"]) / (by_seed[x["seed"]]["steps"] / by_seed[x["seed"]]["seconds"])
                 for x in b["samples"]]
        cpu = [(x["steps"] / x["process_cpu_seconds"]) /
               (by_seed[x["seed"]]["steps"] / by_seed[x["seed"]]["process_cpu_seconds"]) for x in b["samples"]]
        same = all(x["steps"] == by_seed[x["seed"]]["steps"] for x in b["samples"])
        print(f"\nRKM / BlackJAX steps per second, paired by seed: wall {cell(ratio)}, process CPU {cell(cpu)}; "
              f"same step counts per seed: {same}; device {a['environment']['device']}, "
              f"load {a['environment']['load_at_start'][0]:.1f}")


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    host = directory / "host.txt"
    if host.exists():
        print("```\n" + host.read_text().strip() + "\n```\n")
    batched(directory)
    cold(directory)
    warmup(directory)
    panel(directory)
