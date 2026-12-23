"""Shares of a transition's time by kind of work, from the line tables of profile_native.jl.

Usage: python3 profile_summary.py [--lines] <file.tsv>...
       python3 profile_summary.py --table <file.tsv>...  (one table, a column per file)
       python3 profile_summary.py --check <driver.jl>   (how each statement is classified)

Each line of the emitted driver is assigned to one kind of work by its text. The table
gives each kind's share of the samples and, from the measured time per transition and the
gradients per transition in the file's header, its nanoseconds per gradient evaluation.
"""
import re
import sys

# First match wins. The names are those of the emitted text of RKM 0.1.89 and 0.1.91.
KINDS = [
    ("gradient", "gradient call (the target, and the copy of its gradient into the workspace)",
     r"_oracle_value!|^gradient = _julia_store!\(gradient_buffer, (joint\w*|eval)\["),
    ("rest", "random numbers", r"ws\.kernels\.(momentum_and_tree|doubling|choose_leaf|choose_doubling)"),
    ("turn tests", "turn tests: velocities, sums and dot products",
     r"^(turns_\w+|velocity_of_\w+|rho|join_\w+|uturn|turned|span_turn|cross_turn|merged_sum|v_[abcd]) = "),
    ("stores and copies", "turn tests: reading and storing the runs that wait",
     r"waiting_|pending_|tree_first|tree_rho|half_first|half_last|half_rho|path_first|path_last|path_rho|"
     r"saved_|checkpoint_|span_first|span_sum|momentum_sum|old_far|old_near|first_momentum"),
    ("rest", "leapfrog and energy arithmetic",
     r"^(momentum|position|velocity|drift_velocity)\w* = \(\w+_buffer \.=|^(energy\w*|kinetic|log_accept|leaf_log_accept|unusable|diverged|leaf_diverged) = "),
    ("stores and copies", "copies of states (the tree's ends, candidate, proposal, results)",
     r"_julia_store!\((left|right|proposal|candidate|position|momentum|gradient|sub)\w*_buffer|_julia_outputs!|_julia_load"),
    ("rest", "weights and choosing the candidate", r"logaddexp|probability|half_weight|half_accept|sum_log_accept|weight|log_switch|^take|^sub_accept"),
]
REST = ("rest", "loop control, counters and scalars")


def kind(text):
    for group, label, pattern in KINDS:
        if re.search(pattern, text):
            return group, label
    return REST


def check(path):
    """Print how each statement of a driver's text is classified."""
    for number, text in enumerate(open(path).read().splitlines(), 1):
        text = text.strip()
        if text and not text.startswith("local ") and " = args[" not in text:
            print(f"{number:4d} {kind(text)[1][:28]:28s} {text[:130]}")


def main(path):
    lines = open(path).read().splitlines()
    header = dict(re.findall(r"(\w+)=(\S+)", lines[0]))
    rows = [line.split("\t", 3) for line in lines[2:] if line.strip()]
    total = int(header["samples"])
    inside = sum(int(r[1]) for r in rows)
    shares, groups, examples = {}, {}, {}
    for line, count, leaves, text in rows:
        group, label = kind(text.strip())
        shares[label] = shares.get(label, 0) + int(count)
        groups[group] = groups.get(group, 0) + int(count)
        examples.setdefault(label, []).append((int(count), int(line), leaves, text.strip()[:110]))
    per_transition = float(header.get("loaded_us", "nan"))
    gradients = float(header.get("gradients_per_transition", header.get("leaves", "nan")))
    print(f"\n### {header.get('tree')} {header.get('rule')} {header.get('mode')}: {per_transition:.2f} µs per transition "
          f"(emitted function {header.get('emitted_us')} µs), {gradients:.2f} gradients, {total} samples\n")
    outside = total - inside
    groups["rest"] = groups.get("rest", 0) + outside

    def row(label, count):
        return f"| {label} | {100 * count / total:.1f} % | {1e3 * per_transition * count / total / gradients:.0f} |"

    print("| Share | Of the time | ns per gradient evaluation |")
    print("|---|---:|---:|")
    for group in ("gradient", "turn tests", "stores and copies", "rest"):
        print(row(group, groups.get(group, 0)))
    print("\n| Kind of work | Of the time | ns per gradient evaluation |")
    print("|---|---:|---:|")
    for label, count in sorted(shares.items(), key=lambda kv: -kv[1]) + [("outside the driver (the loop around it, key, inputs)", outside)]:
        print(row(label, count))
    if "--lines" in sys.argv:
        for label, items in examples.items():
            print(f"\n{label}:")
            for count, line, leaves, text in sorted(items, reverse=True)[:8]:
                print(f"  {100 * count / total:5.1f} %  line {line:4d}  [{leaves[:70]}]  {text}")


def table(paths):
    """One table of several line tables: ns per gradient evaluation (share), a column per file.

    The time per gradient is that of the emitted function as shipped, measured without the
    profiler (`emitted_us`); the profile gives the shares.
    """
    columns = []
    for path in paths:
        lines = open(path).read().splitlines()
        header = dict(re.findall(r"(\w+)=(\S+)", lines[0]))
        total = int(header["samples"])
        per_gradient = 1e3 * float(header["emitted_us"]) / float(header["gradients_per_transition"])
        kinds, groups = {}, {}
        inside = 0
        for line, count, leaves, text in (l.split("\t", 3) for l in lines[2:] if l.strip()):
            group, label = kind(text.strip())
            kinds[label] = kinds.get(label, 0) + int(count)
            groups[group] = groups.get(group, 0) + int(count)
            inside += int(count)
        outside = "outside the emitted function (the loop around it, key, inputs)"
        kinds[outside] = total - inside
        groups["rest"] = groups.get("rest", 0) + total - inside
        columns.append((header.get("tree"), per_gradient, total, kinds, groups))
    labels = {label: group for group, label, _ in KINDS}
    labels[REST[1]] = "rest"
    labels["outside the emitted function (the loop around it, key, inputs)"] = "rest"

    def cells(pick):
        return " | ".join(f"{c[1] * pick(c) / c[2]:.0f} ({100 * pick(c) / c[2]:.0f} %)" for c in columns)

    print("| Kind of work | " + " | ".join(str(c[0]) for c in columns) + " |")
    print("|---|" + "---:|" * len(columns))
    for group in ("gradient", "turn tests", "stores and copies", "rest"):
        members = [label for label, g in labels.items() if g == group]
        if len(members) > 1:
            print(f"| **{group}** | " + cells(lambda c: c[4].get(group, 0)) + " |")
        for label in members:
            print(f"| {label} | " + cells(lambda c: c[3].get(label, 0)) + " |")
    print("| **all, ns per gradient evaluation** | " + " | ".join(f"{c[1]:.0f}" for c in columns) + " |")


if __name__ == "__main__":
    paths = [path for path in sys.argv[1:] if not path.startswith("--")]
    if "--table" in sys.argv:
        table(paths)
        paths = []
    for path in paths:
        check(path) if "--check" in sys.argv else main(path)
