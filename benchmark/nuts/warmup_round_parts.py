"""Where the size of an emitted warm-up round is: traced equations per function of the module.

usage: warmup_round_parts.py MODULES_DIR TREE OUT.json [--arm rkm|blackjax] [--chains N] [--dimension D]
           [--max-depth K] [--transitions N] [--hlo FILE] [--compile]

Builds the round exactly as benchmark/nuts/warmup_round_jax.py does (TREE is the package tree
whose python/ directory is imported), traces it once and counts

- the equations of the traced program, by primitive and by nesting (loop bodies, branches);
- for the emitted module, the equations that each top-level function of warmup.py made, taken
  from the innermost frame of an equation that lies in warmup.py, and the same per line range
  of the nested function that made it;
- the operations of the lowered program (StableHLO text), by name, and every while loop with
  the number of values it carries.

With --compile it also times lowering and compiling. No call of the compiled round is made.
"""
import sys

sys.dont_write_bytecode = True
import argparse, ast, collections, importlib.util, json, os, re
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np


def logdensity(q):
    return -0.5 * jnp.sum(q * q)


def rkm(args, positions):
    sys.path.insert(0, str(Path(args.tree) / "python"))
    from rkm_state import quorum_thresholds
    from rkm_warmuphmc import warmuphmc_state

    spec = importlib.util.spec_from_file_location("warmup_module", args.modules / "warmup.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    method = module.bind(value_and_gradient=lambda q, control: (logdensity(q), -q))
    state_spec = json.loads((args.modules / "warmup_spec.json").read_text())
    states = [warmuphmc_state(method, state_spec, key=jax.random.key(args.seed + c), position=positions[c],
                              inverse_mass=np.ones(args.dimension), dtype=jnp.float64)
              for c in range(args.chains)]
    batch = jax.tree.map(lambda *xs: jnp.stack(xs), *states)
    if "logdensity" in method.QUANTITIES and "gradient" in method.QUANTITIES:
        for name, value in (("logdensity", jax.vmap(logdensity)(positions)), ("gradient", -positions)):
            batch = jax.vmap(method.WRITERS[method.QUANTITIES.index(name)])(batch, value)
    carry = jax.jit(method.begin_quorum, static_argnums=1)(batch, args.chains - 1, quorum_thresholds())
    carry = jax.block_until_ready(carry)
    return method.round_quorum, (carry,), method


def blackjax_arm(args, positions):
    import blackjax

    def run(key, position):
        warmup = blackjax.window_adaptation(blackjax.nuts, logdensity, max_num_doublings=args.max_depth)
        (state, parameters), info = warmup.run(key, position, num_steps=args.transitions)
        return state, parameters["step_size"], jnp.sum(info.info.num_integration_steps)

    keys = jax.random.split(jax.random.key(args.seed), args.chains)
    return jax.vmap(run), (keys, positions), None


def subjaxprs(eqn):
    """The programs an equation holds (loop bodies, branches, called functions), with a label each."""
    out = []
    for key, value in eqn.params.items():
        values = value if isinstance(value, (tuple, list)) else (value,)
        for i, v in enumerate(values):
            inner = getattr(v, "jaxpr", v)
            if hasattr(inner, "eqns"):
                out.append((f"{key}[{i}]" if len(values) > 1 else key, inner))
    return out


def module_frames(eqn, module_file):
    """Frames of the equation's traceback that lie in the emitted module, innermost first."""
    tb = getattr(eqn.source_info, "traceback", None)
    if tb is None:
        return []
    frames = []
    try:
        raw = tb.frames
    except Exception:
        raw = []
    for f in raw:
        name = getattr(f, "file_name", None)
        if name == module_file:
            frames.append((getattr(f, "function_name", "?"), getattr(f, "line_num", None) or getattr(f, "start_line", 0)))
    return frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("modules", type=Path)
    parser.add_argument("tree")
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm", choices=("rkm", "blackjax"), default="rkm")
    parser.add_argument("--dimension", type=int, default=100)
    parser.add_argument("--chains", type=int, default=512)
    parser.add_argument("--max-depth", type=int, default=8)
    parser.add_argument("--transitions", type=int, default=32)
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--hlo", type=Path)
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        jax.config.update("jax_include_full_tracebacks_in_locations", True)
    except Exception:
        pass
    positions = jax.block_until_ready(jax.random.normal(jax.random.key(args.seed + 1), (args.chains, args.dimension)))
    function, inputs, method = (rkm if args.arm == "rkm" else blackjax_arm)(args, positions)
    module_file = str(args.modules / "warmup.py") if args.arm == "rkm" else None

    started = perf_counter()
    closed = jax.make_jaxpr(function)(*inputs)
    traced_seconds = perf_counter() - started

    # Every function of the module with the functions that enclose it, by line.
    defs = []
    if module_file:
        tree = ast.parse(Path(module_file).read_text())

        def collect(node, chain):
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.FunctionDef):
                    here = chain + (child.name,)
                    defs.append((child.lineno, child.end_lineno, here))
                    collect(child, here)
                else:
                    collect(child, chain)

        collect(tree, ())

    def chain_of(line):
        best = ()
        for a, b, chain in defs:
            if a <= line <= b and len(chain) > len(best):
                best = chain
        return best or ("<module>",)

    primitives = collections.Counter()
    exclusive = collections.Counter()
    inclusive = collections.Counter()
    by_depth = collections.Counter()
    loops = []
    conds = collections.Counter()
    total = 0

    def walk(jaxpr, depth, context):
        nonlocal total
        for eqn in jaxpr.eqns:
            total += 1
            name = eqn.primitive.name
            primitives[name] += 1
            by_depth[depth] += 1
            if module_file:
                frames = module_frames(eqn, module_file)
                chain = chain_of(frames[0][1]) if frames else ("<outside the module>",)
                exclusive["/".join(chain)] += 1
                for k in range(1, min(len(chain), 6) + 1):
                    inclusive["/".join(chain[:k])] += 1
            inner = subjaxprs(eqn)
            if name in ("while", "scan"):
                sizes = {label: sum(1 for _ in iter_eqns(j)) for label, j in inner}
                loops.append(dict(primitive=name, depth=depth, inputs=len(eqn.invars), outputs=len(eqn.outvars),
                                  equations=sizes))
            if name == "cond":
                conds[len(eqn.outvars)] += 1
            for label, j in inner:
                walk(j, depth + 1, context + (name,))

    def iter_eqns(jaxpr):
        for eqn in jaxpr.eqns:
            yield eqn
            for _, j in subjaxprs(eqn):
                yield from iter_eqns(j)

    walk(closed.jaxpr, 0, ())
    receipt = dict(arm=args.arm, settings={k: str(v) for k, v in vars(args).items()},
                   trace_seconds=traced_seconds, equations=total,
                   primitives=primitives.most_common(40), by_depth=sorted(by_depth.items()),
                   cond_outputs=sorted(conds.items()), loops=loops,
                   by_function_inclusive=inclusive.most_common(120), by_function_exclusive=exclusive.most_common(80),
                   versions={p: importlib.metadata.version(p) for p in ("jax", "jaxlib")})

    started = perf_counter()
    lowered = jax.jit(function).lower(*inputs)
    receipt["lower_seconds"] = perf_counter() - started
    text = lowered.as_text()
    if args.hlo:
        args.hlo.write_text(text)
    ops = collections.Counter(re.findall(r"=\s+(?:\"?)((?:stablehlo|chlo|func)\.[a-z_0-9]+|call)\b", text))
    receipt["hlo"] = dict(lines=text.count("\n"), bytes=len(text), functions=len(re.findall(r"^\s*func\.func", text, re.M)),
                          operations=sum(ops.values()), by_name=ops.most_common(40))
    whiles = []
    for m in re.finditer(r"stablehlo\.while\(([^)]*)\)", text):
        whiles.append(m.group(1).count("=") or m.group(1).count("%"))
    receipt["hlo"]["while_carried"] = whiles
    if args.compile:
        started = perf_counter()
        lowered.compile()
        receipt["compile_seconds"] = perf_counter() - started
    receipt["load"] = os.getloadavg()
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    short = {k: receipt[k] for k in ("arm", "trace_seconds", "equations", "lower_seconds") if k in receipt}
    short["hlo_operations"] = receipt["hlo"]["operations"]
    short["while_carried"] = whiles
    if "compile_seconds" in receipt:
        short["compile_seconds"] = receipt["compile_seconds"]
    print(json.dumps(short))


if __name__ == "__main__":
    import importlib.metadata
    main()
