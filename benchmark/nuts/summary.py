"""Summarize native or JAX receipts; pass a second JAX receipt for a paired comparison."""
import json
from math import comb
from pathlib import Path
import statistics
import sys


def interval(values):
    # The Bayesian bootstrap weights are Dirichlet(1,...,1). Their cumulative
    # sums are uniform order statistics, so the rank of the weighted median is
    # 1 + Binomial(n-1, 0.5). Invert that CDF for an equal-tailed 95% interval.
    values = sorted(values)
    n = len(values) - 1
    weight = 0
    for k in range(n + 1):
        weight += comb(n, k)
        if 40 * weight >= 2**n:
            return statistics.median(values), values[k], values[n-k]


def summarize(label, rows, units):
    count = sum(row["transitions"] for row in rows)
    work = "gradients" if units == "gradients/s" else "steps"
    rates = [row[work] / row["seconds"] for row in rows]
    median, low, high = interval(rates)
    totals = {key: sum(row[key] for row in rows) for key in ("steps", "divergences", work)}
    print(f"{label}: {median:.3g} {units} [{low:.3g}, {high:.3g}], "
          f"{count} transitions, {totals['steps']} steps, {totals['divergences']} divergences")
    if work == "gradients":
        allocs = sum(row["allocations"] for row in rows)
        size = sum(row["bytes"] for row in rows)
        print(f"  {totals[work]} gradient calls, {allocs/count:.1f} allocations/transition, "
              f"{size/count:,.0f} bytes/transition")


def compare_rates(label, candidate, reference, work):
    ref_by_seed = {row["seed"]: row for row in reference}
    if not (len(candidate) == len(reference) == len(ref_by_seed)
            and {row["seed"] for row in candidate} == ref_by_seed.keys()):
        raise ValueError("paired rates require one batch per seed in both receipts")
    ratios = []
    for row in candidate:
        ref = ref_by_seed[row["seed"]]
        if row["transitions"] != ref["transitions"]:
            raise ValueError("paired batches have different transition counts")
        ratios.append((row[work] / row["seconds"]) / (ref[work] / ref["seconds"]))
    median, low, high = interval(ratios)
    print(f"{label} throughput ratio: {median:.3g} [{low:.3g}, {high:.3g}]")


def main(path, other=None):
    receipt = json.loads(Path(path).read_text())
    if "factory" in receipt:
        print(f"Trace + lower {receipt['trace_and_lower_seconds']:.2g} s, "
              f"compile {receipt['compile_seconds']:.2g} s")
        if "first_call_seconds" in receipt:
            print(f"First synchronized step {receipt['first_call_seconds']:.2g} s")
        summarize(receipt["factory"], receipt["samples"], "steps/s")
        if other:
            ref = json.loads(Path(other).read_text())
            if (receipt["settings"] != ref["settings"]
                    or receipt["checkpoint"]["export_sha256"] != ref["checkpoint"]["export_sha256"]
                    or any(receipt["environment"][k] != ref["environment"][k]
                           for k in ("device_kind", "precision", "versions"))):
                raise ValueError("paired receipts require matching panel settings and device")
            compare_rates(f"{receipt['factory']} / {ref['factory']}", receipt["samples"], ref["samples"], "steps")
    else:
        if other:
            raise ValueError("a Julia receipt already contains all native arms")
        for name, samplers in receipt["samples"].items():
            for sampler, rows in samplers.items():
                summarize(f"{name} {sampler}", rows, "gradients/s")
            if "Candidate" in samplers:
                for ref in ("DynamicHMC", "AdvancedHMC", "Published"):
                    if ref not in samplers:
                        continue
                    compare_rates(f"{name} Candidate / {ref}", samplers["Candidate"], samplers[ref], "gradients")


if __name__ == "__main__":
    main(*sys.argv[1:])
