"""What a branch of the emitted warm-up round costs to trace and to compile: the same round with
some of its branches written as selections.

usage: warmup_round_variants.py MODULES_DIR TREE WORK_DIR OUT.json [--variants a,b,...] [--reps N] [--calls]
           [--blackjax] [--dimension D] [--chains N]

The text of MODULES_DIR/warmup.py is copied once per variant with a rewrite of the method's
branches (`jax.lax.cond(_boolean(c), when_c, unless_c)`, RKM's emitter prints these):

  emitted   no rewrite
  all       every such branch runs both sides and selects each result (`jnp.where`)
  large     only the branches named in LARGE
  small     every such branch except those in LARGE
  flat      as `all`, and a result that an inner branch selected against the value it had before
            both branches is selected once, by the two tests together
  barrier   with one of the above: each test of a selection goes through `optimization_barrier`
  count     the evaluation loop runs COUNT times for every chain, not a count read from each chain
  shared    the batch entry gives every chain the first chain's count, as one value (for a module
            whose method names no common quantity, or one emitted before RKM gave the batch one count)
  own       the reverse, for a module whose batch entry already does so: each chain runs its own count
  nochecks  no runtime check of a kernel runs
  checkbarrier  each runtime check reads the chains' flags through `optimization_barrier` (for a
            module emitted by ReactiveKernels before 0.2.284, whose check reduces the flags where
            they are computed)
  checkfused  the reverse, for a module emitted by ReactiveKernels 0.2.284 or later, whose check
            already reads them so: the check reduces the flags where they are computed
Join them with `+`, as in flat+count.

Under `vmap` with a test that differs between chains JAX itself turns a `cond` into both sides
and selections, and before each side it selects every value the side reads between the value and
its `stop_gradient` (the rule that keeps reverse differentiation finite). The rewrite keeps the
selections of the results and drops those of the inputs, so the results are the same numbers.

One state is built with the unchanged module; each variant's `round_quorum` is traced, lowered and
compiled REPS times in turn. Counted per variant: traced equations, operations of the lowered
program, instructions of the program after the backend's optimizations. With --calls each variant
runs the round once more than it needs to, and its results are compared with the unchanged one's.
With --alternate N every variant's round then runs N more times, one variant after another, so that a
change of the host's load meets all of them; read the least of those times.
With --checkify DIR three more arms map the chain's `run` over the chains as the fit drivers do, with one
count for the batch: run:raise (the unchanged module), run:checkify (DIR's `warmup_checkify.py`, or its
`warmup.py` if it has none: the module written with `runtime_checks = :checkify`, traced and compiled as
python/rkm_checks.py compiles it) and run:<variant>.
"""
import sys

sys.dont_write_bytecode = True
import argparse, collections, importlib.util, json, os, re, shutil
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

LARGE = ("when_active", "when_in_transition", "when_starting")
HELPER = '''
_PROBE_BARRIER = False
_PROBE_MERGED = {}   # id of a selected value -> (test, value where it holds, value where it does not, the value)
_PROBE_TESTS = {}

def _probe_select(test, yes, no):
    import jax
    import jax.numpy as jnp
    a, b = yes(), no()
    return jax.tree.map(lambda x, y: jnp.where(test, x, y), a, b)

def _probe_test(kind, *tests):
    # One array per combined test, however many values it selects.
    import jax
    import jax.numpy as jnp
    key = (kind,) + tuple(id(t) for t in tests)
    if key not in _PROBE_TESTS:
        value = jnp.logical_not(tests[0]) if kind == "not" else jnp.logical_and(*tests) if kind == "and" else tests[0]
        if kind == "use" and _PROBE_BARRIER:
            value = jax.lax.optimization_barrier(value)
        _PROBE_TESTS[key] = (value, tests)
    return _PROBE_TESTS[key][0]

def _probe_flat(test, yes, no):
    # Both sides, then one selection per result. A result that one side leaves as it was and
    # the other side already selected against that same old value is selected once, by both tests.
    import jax
    import jax.numpy as jnp
    a, b = yes(), no()
    def one(x, y):
        if x is y:
            return x
        ex, ey = _PROBE_MERGED.get(id(x)), _PROBE_MERGED.get(id(y))
        if ex is not None and ex[2] is y:
            t, new, old = _probe_test("and", test, ex[0]), ex[1], y
        elif ex is not None and ex[1] is y:
            t, new, old = _probe_test("and", test, _probe_test("not", ex[0])), ex[2], y
        elif ey is not None and ey[2] is x:
            t, new, old = _probe_test("and", _probe_test("not", test), ey[0]), ey[1], x
        elif ey is not None and ey[1] is x:
            t, new, old = _probe_test("and", _probe_test("not", test), _probe_test("not", ey[0])), ey[2], x
        else:
            t, new, old = test, x, y
        out = jnp.where(_probe_test("use", t), new, old)
        _PROBE_MERGED[id(out)] = (t, new, old, out)
        return out
    return jax.tree.map(one, a, b)

'''
BRANCH = re.compile(r"jax\.lax\.cond\((_boolean\([^()]*\)), (when_\w+), (unless_\w+)\)")
COUNT = "count_segment_evaluations = _repeat_count(segment_evaluations)"


def logdensity(q):
    return -0.5 * jnp.sum(q * q)


# The batch entry maps with `jax.vmap`, or with `rkm_checks.lanes` in a module written with checkify.
BATCH = re.compile(r"        states = (jax\.vmap|rkm_checks\.lanes)\(lambda s: _after_round\(run\(s\)\)\)\(states\)\n")
SHARED = ('        _at = QUANTITIES.index("segment_evaluations")\n'
          '        _count = states[0][_at][0]\n'
          '        states = {0}(lambda s: _after_round(run(_writer(_at)(s, _count))))(states)\n')
# The batch entry of a method that names the count as common to the batch (`QuorumMethod`'s `common`) gives it to a
# chain's round and, where the module maps the step between rounds by itself, to that step too.
COMMON = "_with_common(s, common)"
CHECK = "jax.lax.cond(jnp.all(v), lambda: None, lambda: jax.debug.callback(check, v))"
# A check's rule for a batch reduces the chains' flags to one. ReactiveKernels before 0.2.284 wrote
# the first text, which the GPU compiler joins with the kernel that computes the flags; from 0.2.284
# it writes the second, which reads the flags as an array of their own.
FUSED = "checked(jnp.all(v))"
APART = "checked(jnp.all(jax.lax.optimization_barrier(v)))"
CHECK_VARIANTS = ("nochecks", "checkbarrier", "checkfused")


def rewrite(text, variant, count):
    """`variant` is a `+`-joined set: all | large | small (plain selections), flat (one selection per
    result where the sides allow it), barrier (each test of a selection is an array of its own, kept out
    of the kernels that read it), count (the evaluation loop's count is the number COUNT for every chain),
    shared (the batch entry gives every chain the first chain's count, as one value), own (the batch entry
    lets each chain run its own count again), nochecks (no runtime check), checkbarrier (each runtime check
    reads its flags as an array of their own), checkfused (each runtime check reduces its flags where they
    are computed)."""
    if "rkm_checks.guarded(" in text:
        raise SystemExit("MODULES_DIR/warmup.py writes its branches around the target as `rkm_checks.guarded(...)`, "
                         "which no variant rewrites, so the counts would leave them out. Give a module written with "
                         "the default `runtime_checks = :raise`, and one of `:checkify` with --checkify DIR.")
    features = set(variant.split("+"))
    counts = collections.Counter()

    def one(match):
        large = match.group(2) in LARGE
        if "flat" in features:
            helper = "_probe_flat"
        elif "all" in features or "large" in features and large or "small" in features and not large:
            helper = "_probe_select"
        else:
            counts["cond"] += 1
            return match.group(0)
        counts[helper] += 1
        return f"{helper}({match.group(1)}, {match.group(2)}, {match.group(3)})"

    text = BRANCH.sub(one, text)
    if "count" in features:
        assert text.count(COUNT) == 1
        text = text.replace(COUNT, f"count_segment_evaluations = {count}")
        counts["count"] = count
    if "shared" in features:
        # The batch entry passes the first chain's count to every chain, so the loop's bound is one value.
        assert len(BATCH.findall(text)) == 1, "the batch entry already gives the chains one count: see `own`"
        text = BATCH.sub(lambda m: SHARED.format(m.group(1)), text)
        counts["shared"] = 1
    if "own" in features:
        assert text.count(COMMON) in (1, 2), "the batch entry gives the chains no common count: see `shared`"
        text = text.replace(COMMON, "s")
        counts["own"] = 1
    chosen = features.intersection(CHECK_VARIANTS)
    if chosen:
        # The module's runtime checks: none, or the rule for a batch that the module does not have.
        assert len(chosen) == 1, f"one of {', '.join(CHECK_VARIANTS)} at a time, not {sorted(chosen)}"
        counts["checks"] = text.count(CHECK)
        assert counts["checks"] > 0, ("the module has no runtime check of the default mode: one written with "
                                      "`runtime_checks = :checkify` checks through checkify, which these "
                                      "variants do not rewrite")
        fused, apart = text.count(FUSED), text.count(APART)
        assert {fused, apart} == {0, counts["checks"]}, (
            f"{counts['checks']} runtime checks, of which {fused} reduce their flags where they are computed "
            f"and {apart} read them through a barrier: this is not a text of `_rk_check` that the script knows")
        if "nochecks" in features:
            text = text.replace(CHECK, "pass")
        elif "checkbarrier" in features:
            assert fused, "the module's checks already read their flags through a barrier: see `checkfused`"
            text = text.replace(FUSED, APART)
        else:
            assert apart, "the module's checks reduce their flags where they are computed: see `checkbarrier`"
            text = text.replace(APART, FUSED)
        counts["emitted_check_rule"] = "fused" if fused else "apart"
    helper = HELPER.replace("_PROBE_BARRIER = False", "_PROBE_BARRIER = True") if "barrier" in features else HELPER
    marker = "def bind(**bindings):"
    assert text.count(marker) == 1
    return text.replace(marker, helper + marker), dict(counts)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.bind(value_and_gradient=lambda q, control: (logdensity(q), -q))


def count_equations(jaxpr, primitives):
    n = 0
    for eqn in jaxpr.eqns:
        n += 1
        primitives[eqn.primitive.name] += 1
        for value in eqn.params.values():
            for v in value if isinstance(value, (tuple, list)) else (value,):
                inner = getattr(v, "jaxpr", v)
                if hasattr(inner, "eqns"):
                    n += count_equations(inner, primitives)
    return n


def lowered_operations(text):
    return collections.Counter(re.findall(r"=\s+\"?((?:stablehlo|chlo|func)\.[a-z_0-9]+)", text))


def optimized_instructions(text):
    """Instructions of an optimized HLO module by opcode, fused ones apart from the others."""
    outer, fused, where = collections.Counter(), collections.Counter(), None
    for line in text.splitlines():
        s = line.strip()
        head = re.match(r"(?:ENTRY )?%?([\w.\-]+) \(.*\{$", s)
        if head:
            where = head.group(1)
            continue
        if " = " not in s:
            continue
        rest = s.split(" = ", 1)[1]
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
        op = re.match(r"([a-z][a-z0-9\-]*)\(", rest)
        if op and op.group(1) != "parameter":
            (fused if where and where.startswith("fused_computation") else outer)[op.group(1)] += 1
    return outer, fused


def plain_leaves(tree):
    """Every array of a result as numpy, a key as its words."""
    out = []
    for x in jax.tree.leaves(tree):
        if jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key):
            x = jax.random.key_data(x)
        out.append(np.asarray(x))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modules", type=Path)
    parser.add_argument("tree", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--variants", default="emitted,all,large,small")
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--calls", action="store_true")
    parser.add_argument("--alternate", type=int, default=0,
                        help="with --calls: this many more calls of every variant, in turn")
    parser.add_argument("--blackjax", action="store_true")
    parser.add_argument("--dimension", type=int, default=100)
    parser.add_argument("--chains", type=int, default=512)
    parser.add_argument("--max-depth", type=int, default=8)
    parser.add_argument("--transitions", type=int, default=32)
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--count", type=int, default=256, help="the evaluation loop's count for the variant `count`")
    parser.add_argument("--optimized", type=Path, help="directory for each variant's optimized program text")
    parser.add_argument("--checkify", type=Path,
                        help="a directory with the module written with runtime_checks = :checkify, as "
                             "warmup_checkify.py (benchmark/nuts/emit_jax.jl) or as its warmup.py")
    parser.add_argument("--checkify-variants", default="",
                        help="with --checkify: variants of --variants whose `run` is mapped too, as run:<variant>")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_enable_compilation_cache", False)
    sys.path.insert(0, str(args.tree / "python"))
    from rkm_state import quorum_thresholds
    from rkm_warmuphmc import warmuphmc_state

    positions = jax.block_until_ready(jax.random.normal(jax.random.key(args.seed + 1), (args.chains, args.dimension)))
    started = perf_counter()
    # The chains' states are small arrays made one by one: on the CPU, then moved to the device once.
    with jax.default_device(jax.devices("cpu")[0]):
        method = load(args.modules / "warmup.py", "warmup_emitted")
        state_spec = json.loads((args.modules / "warmup_spec.json").read_text())
        states = [warmuphmc_state(method, state_spec, key=jax.random.key(args.seed + c), position=positions[c],
                                  inverse_mass=np.ones(args.dimension), dtype=jnp.float64)
                  for c in range(args.chains)]
        batch = jax.tree.map(lambda *xs: jnp.stack(xs), *states)
        if "logdensity" in method.QUANTITIES and "gradient" in method.QUANTITIES:
            for name, value in (("logdensity", jax.vmap(logdensity)(positions)), ("gradient", -positions)):
                batch = jax.vmap(method.WRITERS[method.QUANTITIES.index(name)])(batch, value)
    batch = jax.device_put(batch, jax.devices()[0])
    carry = jax.block_until_ready(
        jax.jit(method.begin_quorum, static_argnums=1)(batch, args.chains - 1, quorum_thresholds()))
    state_seconds = perf_counter() - started
    evaluations = method.QUANTITIES.index("evaluations")

    arms = {}
    for variant in args.variants.split(","):
        directory = args.work / variant
        directory.mkdir(parents=True, exist_ok=True)
        text, counts = rewrite((args.modules / "warmup.py").read_text(), variant, args.count)
        (directory / "warmup.py").write_text(text)
        shutil.copy(args.modules / "warmup_spec.json", directory / "warmup_spec.json")
        arms[variant] = (load(directory / "warmup.py", "warmup_" + variant.replace("+", "_")).round_quorum, (carry,), counts)
    if args.checkify:
        # What the fit drivers compile for a round (python/rkm_lanes.py): the chain's `run` mapped over the
        # chains with one count for the batch, from a module written with `runtime_checks = :checkify`.
        # Its checks are values that the compiled program returns (python/rkm_checks.py): none calls the
        # host or branches on it. (That module's own `round_quorum` is refused by checkify, because the
        # round maps loops that run differently long in the chains.) `run:raise` is the same map of the
        # unchanged module, `run:<variant>` of a rewritten one.
        import rkm_checks
        at = method.QUANTITIES.index("segment_evaluations")

        def stepped(bound, mapper):
            def one_round(states):
                count = states[0][at][0]
                return mapper(lambda s: bound.run(bound.WRITERS[at](s, count)))(states)
            return one_round

        arms["run:raise"] = (stepped(method, jax.vmap), (carry.states,), dict(states=True))
        for variant in filter(None, args.checkify_variants.split(",")):
            bound = load(args.work / variant / "warmup.py", "warmup_run_" + variant.replace("+", "_"))
            arms["run:" + variant] = (stepped(bound, jax.vmap), (carry.states,), dict(states=True))
        beside = args.checkify / "warmup_checkify.py"
        checked = load(beside if beside.exists() else args.checkify / "warmup.py", "warmup_checkify")
        assert list(checked.QUANTITIES) == list(method.QUANTITIES), "the two modes carry different values"
        arms["run:checkify"] = (stepped(checked, rkm_checks.lanes), (carry.states,), dict(states=True, checkify=True))
    if args.blackjax:
        import blackjax

        def run(key, position):
            warmup = blackjax.window_adaptation(blackjax.nuts, logdensity, max_num_doublings=args.max_depth)
            (state, parameters), info = warmup.run(key, position, num_steps=args.transitions)
            return state, parameters["step_size"], jnp.sum(info.info.num_integration_steps)

        arms["blackjax"] = (jax.vmap(run), (jax.random.split(jax.random.key(args.seed), args.chains), positions), {})

    device = jax.tree.leaves(carry)[0].device
    result = dict(settings={k: str(v) for k, v in vars(args).items()}, state_seconds=state_seconds, variants={},
                  environment=dict(device=str(device), device_kind=device.device_kind, load=os.getloadavg(),
                                   xla_flags=os.environ.get("XLA_FLAGS"),
                                   gpu_slot_shared=os.environ.get("KB_COMPUTE_GPU_SHARED"),
                                   versions={p: importlib.metadata.version(p) for p in ("jax", "jaxlib")}))
    references = {}
    kept = {}
    for rep in range(args.reps):
        for variant, (function, inputs, counts) in arms.items():
            entry = result["variants"].setdefault(variant, dict(rewritten=counts, runs=[]))
            t0 = perf_counter()
            checkified = bool(counts.get("checkify"))
            if checkified:
                traced = rkm_checks.compiled(lambda *xs, function=function: function(*xs)).executable.trace(*inputs)
            else:
                traced = jax.jit(lambda *xs, function=function: function(*xs)).trace(*inputs)
            t1 = perf_counter()
            lowered = traced.lower()
            t2 = perf_counter()
            compiled = lowered.compile()
            t3 = perf_counter()
            if checkified:
                # The program returns (any check failed, the checks, the result); a call raises a failed one.
                program = compiled
                compiled = lambda *xs, program=program: rkm_checks._raise_failed(*program(*xs))
                compiled.as_text = program.as_text
            run = dict(trace_seconds=t1 - t0, lower_seconds=t2 - t1, compile_seconds=t3 - t2, load=os.getloadavg()[0])
            if rep == 0:
                primitives = collections.Counter()
                entry["equations"] = count_equations(traced.jaxpr.jaxpr, primitives)
                entry["primitives"] = primitives.most_common(12)
                ops = lowered_operations(lowered.as_text())
                entry["lowered_operations"] = sum(ops.values())
                entry["lowered_top"] = ops.most_common(8)
                try:
                    text = compiled.as_text()
                    outer, fused = optimized_instructions(text)
                    entry["optimized"] = dict(bytes=len(text), instructions=sum(outer.values()),
                                              fused_instructions=sum(fused.values()), top=outer.most_common(14),
                                              fused_top=fused.most_common(8))
                    if args.optimized:
                        args.optimized.mkdir(parents=True, exist_ok=True)
                        (args.optimized / f"{variant}.hlo.txt").write_text(text)
                except Exception as error:  # the count is an extra; the timings stand without it
                    entry["optimized"] = dict(error=repr(error)[:300])
            if args.calls and rep == 0:
                c0 = perf_counter()
                out = jax.block_until_ready(compiled(*inputs))
                c1 = perf_counter()
                jax.block_until_ready(compiled(*inputs))
                c2 = perf_counter()
                run.update(first_call_seconds=c1 - c0, second_call_seconds=c2 - c1)
                if args.alternate:
                    kept[variant] = (compiled, inputs)
                if variant != "blackjax":
                    states = out if counts.get("states") else out.states
                    run["evaluations"] = int(np.asarray(states[0][evaluations]).sum())
                    # Compared in the chains' states: a round with the first round, a mapped `run` with the
                    # first mapped `run` (the round also runs the chain's step between rounds).
                    leaves = plain_leaves(states)
                    kind = "run" if counts.get("states") else "round"
                    reference = references.get(kind)
                    if reference is None:
                        references[kind] = leaves
                    else:
                        # Equal means every value, with a NaN equal to a NaN at the same place.
                        differing = [i for i, (x, y) in enumerate(zip(leaves, reference))
                                     if x.shape != y.shape or not np.array_equal(x, y, equal_nan=x.dtype.kind == "f")]
                        with np.errstate(invalid="ignore"):
                            gaps = [float(np.nanmax(np.abs(leaves[i].astype(np.float64) - reference[i].astype(np.float64))))
                                    for i in differing if leaves[i].shape == reference[i].shape and leaves[i].size]
                        run["against_emitted"] = dict(leaves=len(leaves), differing_leaves=len(differing),
                                                      largest_gap=max(gaps, default=0.0))
                else:
                    run["evaluations"] = int(np.asarray(out[2]).sum())
            entry["runs"].append(run)
            print(variant, json.dumps(run), flush=True)
            del compiled, lowered, traced
        # The compiled rounds of the first repetition, called in turn.
        for _ in range(args.alternate if kept else 0):
            for variant, (program, inputs) in kept.items():
                c0 = perf_counter()
                jax.block_until_ready(program(*inputs))
                result["variants"][variant].setdefault("alternating_call_seconds", []).append(perf_counter() - c0)
        kept.clear()
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    for variant, entry in result["variants"].items():
        print(variant, entry["rewritten"], "equations", entry["equations"], "lowered", entry["lowered_operations"],
              "optimized", entry["optimized"].get("instructions"), "+fused", entry["optimized"].get("fused_instructions"),
              "trace", [round(r["trace_seconds"] + r["lower_seconds"], 2) for r in entry["runs"]],
              "compile", [round(r["compile_seconds"], 2) for r in entry["runs"]])


if __name__ == "__main__":
    main()
