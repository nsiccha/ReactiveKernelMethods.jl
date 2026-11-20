"""Summarize a native or JAX NUTS receipt. Usage: python summary.py <receipt.json>"""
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


def main(path):
    receipt = json.loads(Path(path).read_text())
    if "factory" in receipt:
        print(f"Trace + lower {receipt['trace_and_lower_seconds']:.2g} s, "
              f"compile {receipt['compile_seconds']:.2g} s")
        if "first_call_seconds" in receipt:
            print(f"First synchronized step {receipt['first_call_seconds']:.2g} s")
        summarize(receipt["factory"], receipt["samples"], "steps/s")
    else:
        for name, samplers in receipt["samples"].items():
            for sampler, rows in samplers.items():
                summarize(f"{name} {sampler}", rows, "gradients/s")


if __name__ == "__main__":
    main(sys.argv[1])
