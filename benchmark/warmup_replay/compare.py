"""Compare two frozen runs of the warm-up cases, value for value.

Usage: python compare.py <reference output> <candidate output>
       python compare.py --digest <output>

For every case: the native run's rounds, target calls and every carried value
both sides hold (exact), and the JAX run's every final leaf both sides hold
(exact bit patterns). Quantities only one side carries are listed, not compared.
`--digest` prints one JSON record per case of a single output: its
measurements and a SHA-256 of each side's final values.
"""
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np


def leaves(entry, prefix=""):
    if "tuple" in entry:
        for i, v in enumerate(entry["tuple"]):
            yield from leaves(v, f"{prefix}.{i}")
    else:
        yield prefix, (entry["dtype"], entry.get("shape"), entry.get("values", entry.get("value")))


def main(reference, candidate):
    reference, candidate = Path(reference), Path(candidate)
    bad = False
    for ref in sorted(p for p in reference.iterdir() if p.is_dir()):
        new = candidate / ref.name
        line = [ref.name]
        if not (new / "measure.json").exists():
            print(ref.name, "MISSING in candidate")
            bad = True
            continue
        a, b = json.loads((ref / "measure.json").read_text()), json.loads((new / "measure.json").read_text())
        if not (a.get("ok") and b.get("ok")):
            same = a.get("ok") == b.get("ok") and a.get("error") == b.get("error")
            print(ref.name, "native run failed:", "same error both sides" if same else f"DIFFERENT {a} | {b}")
            bad |= not same
            continue
        for key in ("rounds", "target_calls", "admitted"):
            if a[key] != b[key]:
                line.append(f"{key} DIFFERS {a[key]} -> {b[key]}")
                bad = True
        line.append(f"target calls {b['target_calls']}, rounds {b['rounds']}")
        line.append(f"native {a['seconds']:.1f}s -> {b['seconds']:.1f}s, source lines {a['source_lines']} -> {b['source_lines']}")
        ca, cb = json.loads((ref / "case.json").read_text()), json.loads((new / "case.json").read_text())
        for which in ("initial", "final"):
            differing, compared, only_a, only_b = [], 0, set(), set()
            for chain, (xa, xb) in enumerate(zip(ca[which], cb[which])):
                only_a |= set(xa) - set(xb)
                only_b |= set(xb) - set(xa)
                for name in sorted(set(xa) & set(xb)):
                    la, lb = dict(leaves(xa[name])), dict(leaves(xb[name]))
                    compared += 1
                    if la != lb:
                        differing.append((chain + 1, name))
            line.append(f"native {which}: {compared} values, {len(differing)} differ" +
                        (f" {differing[:12]}" if differing else ""))
            bad |= bool(differing)
            if which == "final":
                line.append(f"only reference carries {sorted(only_a)}; only candidate carries {sorted(only_b)}")
        ja, jb = ref / "jax_final.npz", new / "jax_final.npz"
        if ja.exists() and jb.exists():
            za, zb = np.load(ja), np.load(jb)
            shared = sorted(set(za.files) & set(zb.files))
            differing = []
            for k in shared:
                x, y = za[k], zb[k]
                if x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes():
                    differing.append(k)
            line.append(f"JAX final: {len(shared)} leaves, {len(differing)} differ" + (f" {differing[:12]}" if differing else ""))
            bad |= bool(differing)
            ra, rb = json.loads((ref / "jax.json").read_text()), json.loads((new / "jax.json").read_text())
            line.append(f"JAX vs native deviation {ra.get('largest_native_deviation')} -> {rb.get('largest_native_deviation')}; "
                        f"JAX first round {ra.get('first_round_seconds', 0):.1f}s -> {rb.get('first_round_seconds', 0):.1f}s, "
                        f"later rounds {ra.get('later_rounds_seconds', 0):.2f}s -> {rb.get('later_rounds_seconds', 0):.2f}s")
        else:
            ea = json.loads((ref / "jax.json").read_text()) if (ref / "jax.json").exists() else "not run"
            eb = json.loads((new / "jax.json").read_text()) if (new / "jax.json").exists() else "not run"
            line.append(f"JAX final missing: reference {ea} | candidate {eb}")
            bad |= ea != eb
        print("\n  ".join(line))
    print("RESULT:", "DIFFERENCES" if bad else "identical on everything compared")
    return 1 if bad else 0


def digest(output):
    records = {}
    for case in sorted(p for p in Path(output).iterdir() if p.is_dir()):
        record = {}
        if (case / "measure.json").exists():
            record["native"] = json.loads((case / "measure.json").read_text())
        if (case / "case.json").exists():
            final = json.loads((case / "case.json").read_text())["final"]
            record["carried"] = sorted(final[0]) if final else []
            record["native_final_sha256"] = hashlib.sha256(json.dumps(final, sort_keys=True).encode()).hexdigest()
        if (case / "jax.json").exists():
            record["jax"] = json.loads((case / "jax.json").read_text())
        if (case / "jax_final.npz").exists():
            h, z = hashlib.sha256(), np.load(case / "jax_final.npz")
            for k in sorted(z.files):
                h.update(f"{k}:{z[k].dtype}:{z[k].shape}:".encode())
                h.update(z[k].tobytes())
            record["jax_final_sha256"] = h.hexdigest()
        records[case.name] = record
    print(json.dumps(records, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(digest(sys.argv[2]) if sys.argv[1] == "--digest" else main(sys.argv[1], sys.argv[2]))
