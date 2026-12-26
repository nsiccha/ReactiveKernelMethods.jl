"""Count the branches and loops of an emitted JAX module and say how large each is.

usage: warmup_round_branches.py MODULE.py [--list N]
For every jax.lax.cond: the values it returns, the statements of its two
branch functions (nested ones included), the branches and loops nested in it,
and whether a branch calls anything but array arithmetic and emitted kernels.
"""
import ast, sys, collections

path = sys.argv[1]
show = int(sys.argv[sys.argv.index("--list") + 1]) if "--list" in sys.argv else 25
tree = ast.parse(open(path).read())

def dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr); node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))

CONTROL = {"jax.lax.cond": "cond", "jax.lax.while_loop": "while", "jax.lax.fori_loop": "fori"}

class Scope:
    def __init__(self, node, parent):
        self.node, self.parent, self.defs = node, parent, {}
    def find(self, name):
        s = self
        while s is not None:
            if name in s.defs:
                return s.defs[name]
            s = s.parent
        return None

def statements(fn):
    """Statements of a function, nested function bodies included, defs themselves not counted."""
    n = 0
    for node in ast.walk(fn):
        if isinstance(node, ast.stmt) and not isinstance(node, (ast.FunctionDef, ast.Return)) and node is not fn:
            n += 1
    return n

def calls(fn):
    out = collections.Counter()
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            out[dotted(node.func)] += 1
    return out

def returned(fn):
    for node in fn.body:
        if isinstance(node, ast.Return) and isinstance(node.value, ast.Tuple):
            return len(node.value.elts)
    return 1

records = []
def visit(node, scope, depth, inside):
    here = Scope(node, scope)
    body = getattr(node, "body", [])
    for child in body:
        if isinstance(child, ast.FunctionDef):
            here.defs[child.name] = child
    for child in body:
        if isinstance(child, ast.FunctionDef):
            visit(child, here, depth, inside)
            continue
        for sub in ast.walk(child):
            if isinstance(sub, ast.Call) and dotted(sub.func) in CONTROL:
                kind = CONTROL[dotted(sub.func)]
                fns = [here.find(a.id) for a in sub.args if isinstance(a, ast.Name)]
                fns = [f for f in fns if f is not None]
                called = collections.Counter()
                for f in fns:
                    called.update(calls(f))
                nested = sum(called[k] for k in CONTROL)
                records.append(dict(kind=kind, line=sub.lineno, names=[f.name for f in fns],
                    values=max([returned(f) for f in fns] or [0]),
                    statements=[statements(f) for f in fns], nested=nested,
                    kernels=sum(v for k, v in called.items() if k.startswith("_kernel_")),
                    other=sorted(k for k in called if not k.startswith(("jnp.", "jax.", "_kernel_", "_scalar_like", "_boolean"))
                        and k not in ("",) and not k.startswith(("when_", "unless_", "body", "condition", "_loop", "_cond")))[:6],
                    inside=inside))
visit(tree, None, 0, None)
# functions nested in functions: visit every FunctionDef body once more for conds whose callers are nested deeper
seen = {(r["kind"], r["line"]) for r in records}
def deep(node, scope):
    here = Scope(node, scope)
    for child in getattr(node, "body", []):
        if isinstance(child, ast.FunctionDef):
            here.defs[child.name] = child
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.FunctionDef):
            deep(child, here)
        elif isinstance(child, (ast.If, ast.For, ast.While, ast.With, ast.Try)):
            deep(child, here)
        else:
            for sub in ast.walk(child):
                if isinstance(sub, ast.Call) and dotted(sub.func) in CONTROL and (CONTROL[dotted(sub.func)], sub.lineno) not in seen:
                    seen.add((CONTROL[dotted(sub.func)], sub.lineno))
                    fns = [here.find(a.id) for a in sub.args if isinstance(a, ast.Name)]
                    fns = [f for f in fns if f is not None]
                    called = collections.Counter()
                    for f in fns:
                        called.update(calls(f))
                    records.append(dict(kind=CONTROL[dotted(sub.func)], line=sub.lineno, names=[f.name for f in fns],
                        values=max([returned(f) for f in fns] or [0]), statements=[statements(f) for f in fns],
                        nested=sum(called[k] for k in CONTROL),
                        kernels=sum(v for k, v in called.items() if k.startswith("_kernel_")),
                        other=sorted(k for k in called if not k.startswith(("jnp.", "jax.", "_kernel_", "_scalar_like", "_boolean",
                            "when_", "unless_")))[:6], inside=None))
deep(tree, None)
records.sort(key=lambda r: r["line"])
kinds = collections.Counter(r["kind"] for r in records)
print(f"{path}: {sum(1 for _ in open(path))} lines; " + ", ".join(f"{v} {k}" for k, v in sorted(kinds.items())))
conds = [r for r in records if r["kind"] == "cond"]
leaf = [r for r in conds if r["nested"] == 0]
small = [r for r in leaf if sum(r["statements"]) <= 4]
print(f"cond: {len(conds)} in all; {len(leaf)} hold no branch or loop; of those {len(small)} have at most 4 statements in both branches together")
by_values = collections.Counter(min(r["values"], 12) for r in conds)
print("values returned by a cond (12 = 12 or more): " + ", ".join(f"{k}: {v}" for k, v in sorted(by_values.items())))
print(f"\nthe {show} smallest cond without anything nested (line, values, statements yes/no, emitted kernels called, names)")
for r in sorted(leaf, key=lambda r: (sum(r["statements"]), r["values"]))[:show]:
    print(f"  {r['line']:5d}  values={r['values']:2d}  statements={r['statements']}  kernels={r['kernels']}  {r['names'][0] if r['names'] else ''}  {r['other']}")
print(f"\nthe {show} largest cond by returned values")
for r in sorted(conds, key=lambda r: -r["values"])[:show]:
    print(f"  {r['line']:5d}  values={r['values']:2d}  statements={r['statements']}  nested={r['nested']}  {r['names'][0] if r['names'] else ''}")
print("\nloops (line, kind, values carried, statements, nested)")
for r in records:
    if r["kind"] != "cond":
        print(f"  {r['line']:5d}  {r['kind']:5s}  values={r['values']:3d}  statements={r['statements']}  nested={r['nested']}  {r['names']}")
