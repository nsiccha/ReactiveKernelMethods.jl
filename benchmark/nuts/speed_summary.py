"""Markdown tables for a speed_native.jl receipt: each arm, and throughput ratios paired by seed."""
import json
from pathlib import Path
import statistics
import sys

sys.dont_write_bytecode = True

from summary import interval


def cell(values, digits=2):
    median, low, high = interval(values)
    return f"{median:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def main(path, clock="cpu_seconds"):
    receipt = json.loads(Path(path).read_text())
    arms = receipt["first_seed_arm_order"]
    for target, samplers in receipt["samples"].items():
        bare = 1e9 * receipt["gradient_seconds"][target]
        print(f"\n### {target}: gradient alone {bare:.0f} ns, load {receipt['load'][target]}\n")
        print("| Arm | µs per transition | Gradients per transition | ns per gradient | ns per gradient beyond the gradient | Allocations per transition | CPU / wall |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for arm in arms:
            rows = samplers[arm]
            per_transition = [1e6 * r[clock] / r["transitions"] for r in rows]
            per_gradient = [1e9 * r[clock] / r["gradients"] for r in rows]
            transitions = sum(r["transitions"] for r in rows)
            gradients = sum(r["gradients"] for r in rows)
            share = sum(r["cpu_seconds"] for r in rows) / sum(r["seconds"] for r in rows)
            divergences = sum(r["divergences"] for r in rows)
            assert divergences == 0, (target, arm, divergences)
            print(f"| {arm} | {cell(per_transition)} | {gradients / transitions:.2f} | {cell(per_gradient, 0)} "
                  f"| {statistics.median(per_gradient) - bare:.0f} | {sum(r['allocations'] for r in rows) / transitions:.1f} | {share:.3f} |")
        print("\n| Gradients per second, paired by seed | Ratio [95% interval] |")
        print("|---|---:|")
        rkm = [a for a in arms if a not in ("DynamicHMC", "AdvancedHMC")]
        pairs = [(a, b) for a in rkm for b in ("DynamicHMC", "AdvancedHMC")]
        pairs += [(a, b) for i, a in enumerate(rkm) for b in rkm[:i]]
        for a, b in pairs:
            by_seed = {r["seed"]: r for r in samplers[b]}
            ratios = [(r["gradients"] / r[clock]) / (by_seed[r["seed"]]["gradients"] / by_seed[r["seed"]][clock])
                      for r in samplers[a]]
            print(f"| {a} / {b} | {cell(ratios)} |")
    if receipt.get("fixed"):
        print("\n### One prepared transition, 50 dimensions, destination-filling gradient\n")
        print("| Tree | Rule | Outputs | Leaves | Fastest µs | Median µs | Mean CPU µs | Bytes | prepare_julia s | First call s |")
        print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for tree, rows in receipt["fixed"].items():
            for r in rows:
                if "error" in r:
                    print(f"| {tree} | {r['rule']} | {r['outputs']} | failed: {r['error'][:120]} |")
                    continue
                print(f"| {tree} | {r['rule']} | {r['outputs']} | {r['leaves']} | {r['fastest_ns'] / 1e3:.2f} "
                      f"| {r['median_ns'] / 1e3:.2f} | {r['mean_cpu_ns'] / 1e3:.2f} | {r['bytes']} "
                      f"| {r['prepare_seconds']:.1f} | {r['first_call_seconds']:.1f} |")


if __name__ == "__main__":
    main(*sys.argv[1:])
