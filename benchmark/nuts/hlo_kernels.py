"""The fused kernels of an optimized HLO text: how many, how large, of which result shape, in which loop.

usage: hlo_kernels.py OPTIMIZED.hlo.txt [...]
The text is what `compiled.as_text()` gives for a compiled JAX program (warmup_round_variants.py writes
one per variant with --optimized DIR). A kernel is a computation that a `fusion` instruction calls, on
the CPU and on the GPU backend alike.
"""
import collections, re, sys

def read(path):
    comps, name, lines = {}, None, []
    for line in open(path):
        s = line.rstrip("\n")
        head = re.match(r"(?:ENTRY )?%?([\w.\-]+) \(.*\{\s*$", s)
        if head and not s.startswith(" "):
            name, lines = head.group(1), []
            comps[name] = (s, lines)
        elif name is not None and s.strip() and s.strip() != "}":
            lines.append(s)
    return comps

def opcode(line):
    if " = " not in line:
        return None
    rest = line.split(" = ", 1)[1]
    if rest.startswith("("):
        depth = 0
        for i, ch in enumerate(rest):
            depth += ch == "("
            depth -= ch == ")"
            if depth == 0:
                rest = rest[i + 1:].lstrip()
                break
    else:
        rest = rest.split(" ", 1)[1] if " " in rest else rest
    m = re.match(r"([a-z][a-z0-9\-]*)\(", rest)
    return m.group(1) if m else None

def main(path):
    comps = read(path)
    sizes = {n: sum(1 for l in ls if opcode(l) not in (None, "parameter")) for n, (_, ls) in comps.items()}
    calls = collections.defaultdict(list)          # computation -> fusion instructions in it
    for n, (_, ls) in comps.items():
        for l in ls:
            if opcode(l) == "fusion":
                shape = re.search(r"= (\(?[a-z0-9]+\[[0-9,]*\])", l)
                callee = re.search(r"calls=%([\w.\-]+)", l)
                op = re.search(r'op_name="([^"]*)"', l)
                calls[n].append((callee.group(1) if callee else "?", shape.group(1) if shape else "tuple", op.group(1) if op else ""))
    fused = {callee: sizes[callee] for fs in calls.values() for callee, _, _ in fs if callee in sizes}
    total = sum(len(v) for v in calls.values())
    print(f"{path.split('/')[-1]}: {len(comps)} computations, {total} fusion instructions, {len(fused)} fused computations holding {sum(fused.values())} instructions")
    by_shape = collections.Counter()
    inst_by_shape = collections.Counter()
    for n, fs in calls.items():
        for callee, shape, op in fs:
            by_shape[shape] += 1
            inst_by_shape[shape] += fused.get(callee, 0)
    print(" fusions by result (count, fused instructions):")
    for shape, c in by_shape.most_common(12):
        print(f"   {shape:22s} {c:4d} {inst_by_shape[shape]:6d}")
    hist = collections.Counter()
    for s in fused.values():
        hist[next(b for b in (5, 10, 20, 40, 80, 160, 320, 10**9) if s <= b)] += 1
    print(" fused computations by size (at most N instructions: count):", sorted(hist.items()))
    big = sorted(fused.items(), key=lambda kv: -kv[1])[:8]
    print(" the largest:", big)
    print(" where the fusions are (computation: fusions, its own instructions):")
    for n, fs in sorted(calls.items(), key=lambda kv: -len(kv[1]))[:8]:
        print(f"   {n[:60]:60s} {len(fs):4d} {sizes[n]:5d}")
    where = collections.Counter()
    for n, fs in calls.items():
        for callee, shape, op in fs:
            where["/".join(op.split("/")[:-1])[:90]] += 1
    print(" fusions by the path of their result (top 14):")
    for k, c in where.most_common(14):
        print(f"   {c:4d} {k}")
    ops = collections.Counter()
    for n in fused:
        for l in comps[n][1]:
            o = opcode(l)
            if o and o != "parameter":
                ops[o] += 1
    print(" fused instructions by opcode:", ops.most_common(14))

for p in sys.argv[1:]:
    main(p)
    print()
