"""Summarize an inference.jl receipt: each seed pools its chains, intervals are across seeds."""
import json
from math import sqrt
from pathlib import Path
import statistics
import sys

from summary import interval


def total(arm, key):
    return sum(chain[key] for chain in arm["chains"])


def measures(arm, draws):
    gradients, cpu = total(arm, "gradients"), total(arm, "thread_seconds")
    return {
        "gradients per draw": gradients / draws,
        "CPU µs per gradient": 1e6 * cpu / gradients,
        "wall µs per gradient": 1e6 * total(arm, "seconds") / gradients,
        "min bulk ESS": min(arm["bulk"]),
        "median bulk ESS": statistics.median(arm["bulk"]),
        "min tail ESS": min(arm["tail"]),
        "min bulk ESS per 1000 gradients": 1000 * min(arm["bulk"]) / gradients,
        "min bulk ESS per CPU second": min(arm["bulk"]) / cpu,
        "median bulk ESS per CPU second": statistics.median(arm["bulk"]) / cpu,
        "min tail ESS per CPU second": min(arm["tail"]) / cpu,
        "bytes per gradient": total(arm, "bytes") / gradients,
        "GC share of wall time": total(arm, "gc_seconds") / total(arm, "seconds"),
    }


def show(label, values, digits=3):
    median, low, high = interval(values)
    print(f"  {label}: {median:.{digits}g} [{low:.{digits}g}, {high:.{digits}g}]")


def disagreement(a, b):
    # Largest standardized difference of pooled means, using each arm's bulk ESS.
    return max(abs(ma - mb) / sqrt(sa**2 / ea + sb**2 / eb) for ma, mb, sa, sb, ea, eb in
               zip(a["mean"], b["mean"], a["std"], b["std"], a["bulk"], b["bulk"]))


NONFINITE = {"nan": float("nan"), "inf": float("inf"), "-inf": float("-inf")}


def numbers(value, path, found):
    """Restore the nonfinite numbers the receipt spells as strings, noting where they are."""
    if isinstance(value, dict):
        return {key: numbers(item, f"{path}.{key}", found) for key, item in value.items()}
    if isinstance(value, list):
        return [numbers(item, f"{path}[{i}]", found) for i, item in enumerate(value)]
    if isinstance(value, str) and value in NONFINITE and path.startswith(".seeds"):
        found.append(path)
        return NONFINITE[value]
    return value


def main(path):
    found = []
    receipt = numbers(json.loads(Path(path).read_text()), "", found)
    if found:
        print(f"{len(found)} nonfinite values, first at: " + ", ".join(found[:8]))
    settings, seeds = receipt["settings"], receipt["seeds"]
    arms = settings["arms"]
    environment = receipt["environment"]
    admitted = [len(seed["tuning"]) for seed in seeds]
    print(f"{len(seeds)} seeds, {settings['chains']} chains with a quorum of {settings['min_completed']} "
          f"({min(admitted)} to {max(admitted)} admitted, {sum(len(seed['warmup']['stuck']) for seed in seeds)} "
          f"left out as stuck), {settings['draws']} draws per chain and arm; "
          f"load average {environment['load_average'][0]:.0f} to {receipt['load_average_end'][0]:.0f}")
    print(f"Model construction and first gradient {environment['model_and_first_gradient_seconds']:.0f} s, "
          f"first warm-up and sampler compilation {environment['sampler_compile_seconds']:.0f} s")

    print(f"Warm-up with {settings['warmup_draws']} retained draws per chain, the admitted chains of a seed:")
    show("CPU seconds", [seed["warmup"]["thread_seconds"] for seed in seeds])
    show("wall seconds", [seed["warmup"]["seconds"] for seed in seeds])
    show("gradients", [seed["warmup"]["gradients"] for seed in seeds], 4)
    show("of which for retained draws", [seed["warmup"]["sampling_gradients"] for seed in seeds], 4)
    tunings = [t for seed in seeds for t in seed["tuning"]]
    print(f"  step size {min(t['step_size'] for t in tunings):.3g} to {max(t['step_size'] for t in tunings):.3g}, "
          f"inverse mass {min(t['inverse_mass_range'][0] for t in tunings):.3g} to "
          f"{max(t['inverse_mass_range'][1] for t in tunings):.3g}, "
          f"mean centering {min(t['controls_mean'] for t in tunings):.3g} to "
          f"{max(t['controls_mean'] for t in tunings):.3g}, "
          f"{sum(seed['warmup']['divergences'] for seed in seeds)} divergences in retained warm-up draws")
    metrics = sorted({t["metric"] for t in tunings})
    print("  metric: " + ", ".join(f"{sum(t['metric'] == m for t in tunings)} chains {m}" for m in metrics)
          + f"; {sum(len(t['convention']) for t in tunings)} replayed transitions, largest relative position "
          f"difference {max(c['native'] for t in tunings for c in t['convention']):.1e} native and "
          f"{max(c['advancedhmc'] for t in tunings for c in t['convention']):.1e} AdvancedHMC")
    print(f"  WarmupHMC's own draws: max R-hat {max(max(seed['warmuphmc']['rhat']) for seed in seeds):.4g}, "
          f"min bulk ESS {statistics.median(min(seed['warmuphmc']['bulk']) for seed in seeds):.4g} (median seed)")

    rows = {arm: [measures(seed["arms"][arm], len(seed["tuning"]) * settings["draws"]) for seed in seeds]
            for arm in arms}
    for arm in arms:
        chains = [chain for seed in seeds for chain in seed["arms"][arm]["chains"]]
        print(f"{arm}: max R-hat {max(max(seed['arms'][arm]['rhat']) for seed in seeds):.4g}, "
              f"{sum(chain['divergences'] for chain in chains)} divergences, "
              f"{sum(chain['gradients'] for chain in chains)} gradients, "
              f"mean acceptance {statistics.mean(chain['acceptance'] for chain in chains):.3g}, "
              f"profile share inside the gradient {receipt['profile'][arm]['gradient_share']:.3g}")
        for key in rows[arm][0]:
            show(key, [row[key] for row in rows[arm]], 4)
        show("lone gradient CPU µs", [1e6 * statistics.mean(chain["gradient_alone"]["thread_seconds"]
                                                             for chain in seed["arms"][arm]["chains"]) for seed in seeds])
        warm = [seed["warmup"]["thread_seconds"] for seed in seeds]
        show("CPU seconds to min bulk ESS 1000, warm-up included",
             [w + 1000 / row["min bulk ESS per CPU second"] for w, row in zip(warm, rows[arm])])

    candidate = arms[0]
    for reference in arms[1:]:
        print(f"{candidate} / {reference}, paired by seed (above one favors {candidate}):")
        for key, inverse in (("CPU µs per gradient", True), ("wall µs per gradient", True),
                             ("gradients per draw", True), ("min bulk ESS per 1000 gradients", False),
                             ("min bulk ESS per CPU second", False), ("median bulk ESS per CPU second", False),
                             ("min tail ESS per CPU second", False)):
            ratios = [(b[key] / a[key]) if inverse else (a[key] / b[key])
                      for a, b in zip(rows[candidate], rows[reference])]
            label = {"CPU µs per gradient": "gradients per CPU second",
                     "wall µs per gradient": "gradients per wall second",
                     "gradients per draw": "draws per gradient"}.get(key, key)
            show(label, ratios)
    pairs = [(a, b) for i, a in enumerate(arms) for b in arms[i+1:]]
    worst = {f"{a} vs {b}": max(disagreement(seed["arms"][a], seed["arms"][b]) for seed in seeds) for a, b in pairs}
    worst.update({f"{a} vs WarmupHMC": max(disagreement(seed["arms"][a], seed["warmuphmc"]) for seed in seeds)
                  for a in arms})
    print("Largest standardized difference of pooled posterior means over all quantities and seeds:")
    for label, value in worst.items():
        print(f"  {label}: {value:.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
