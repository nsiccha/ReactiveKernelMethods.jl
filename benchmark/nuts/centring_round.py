"""Time one round of two versions of an emitted warm-up that adapts its centring.

usage: centring_round.py OLD NEW OUT.json [--chains 256] [--distinct 64] [--repetitions 20] [--seed 1]

OLD and NEW are directories that `emit_centring.jl` wrote under two versions of RKM, for one model and one setting.
Two rounds are timed, and in both of them every chain makes its evaluations and has rows in its halo:

  quiet  no chain asks for the step between rounds
  one    the last chain asks for it, and every other one is a chain of `quiet`

OLD's module runs DISTINCT chains until a round after which some of them ask and some do not. The states before that
round are the chains of both batches, repeated up to CHAINS. So both versions start from the same values and do the
same work, and their results are compared: the script stops if a count, a flag or a key differs, and reports the
largest gap of the other values.

Each `round_quorum` is compiled apart from the timing, once per version, and run once. Then the four rounds are run in
turn REPETITIONS times, each from its own unchanged start. Read the least time and the range: another process on the
card or the host can only add to a time. The load of the host is recorded with every repetition.
"""
import sys

sys.dont_write_bytecode = True

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

# The package's Python runtime (python/).
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from rkm_jax import load_module
from rkm_state import quorum_thresholds
from rkm_warmuphmc import warmuphmc_state


class Version:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.data, self.spec, self.emitted = (json.loads((self.directory / f"{name}.json").read_text())
                                              for name in ("data", "spec", "emit"))
        # Two commits can have one version number, and their modules differ.
        self.emitted["module_sha256"] = hashlib.sha256((self.directory / "method.py").read_bytes()).hexdigest()
        module = load_module(self.directory / "method.py")
        self.method = module.bind(data=module.prepare_data(self.data))
        self.names = self.method.QUANTITIES[:-1]

    def at(self, states, name):
        return np.asarray(states[0][self.names.index(name)])


def starts(version, distinct, seed):
    d = np.shape(version.data["y"])[0] + 2
    positions = 0.5 * np.random.default_rng(seed).standard_normal((distinct, d))
    states = [warmuphmc_state(version.method, version.spec, key=seed + c, position=positions[c],
                              inverse_mass=np.ones(d), dtype=jnp.float64) for c in range(distinct)]
    return jax.tree.map(lambda *values: jnp.stack(values), *states)


def round_with_both(version, states, limit):
    """The states before the first round after which some chains ask for the step and others, with halo rows, do not."""
    method, flag = version.method, version.method.BETWEEN_WHEN
    count = version.names.index("segment_evaluations")
    evaluations = states[0][count][0]
    run = jax.jit(jax.vmap(lambda s: method.run(method.WRITERS[count](s, evaluations))))
    step = jax.jit(jax.vmap(lambda s: jax.lax.cond(s[0][flag], method.between, lambda s: s, s)))
    for number in range(1, limit + 1):
        after = run(states)
        asks = np.asarray(after[0][flag])
        quiet = ~asks & (version.at(states, "halo_size") > 0) & (version.at(after, "phase") <= 3)
        if asks.any() and quiet.any():
            return states, number, np.flatnonzero(asks), np.flatnonzero(quiet)
        states = step(after)
    raise RuntimeError(f"no round of the first {limit} has chains that ask for the step beside chains that do not")


def compared(version, states, others):
    """The largest gap of the floating-point values of two results, relative to one or to their size."""
    gap = 0.0
    for name, a, b in zip(version.names, states[0], others[0], strict=True):
        for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
            x, y = np.asarray(x), np.asarray(y)
            if x.dtype.kind != "f":
                assert np.array_equal(x, y), f"the versions differ in {name}"
                continue
            finite = np.isfinite(x)
            assert np.array_equal(finite, np.isfinite(y)), f"the versions differ in {name}"
            scale = np.maximum(np.abs(x[finite]), 1.0)
            gap = max(gap, float(np.max(np.abs(x[finite] - y[finite]) / scale, initial=0.0)))
    return gap


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("old")
    parser.add_argument("new")
    parser.add_argument("output", type=Path)
    parser.add_argument("--chains", type=int, default=256)
    parser.add_argument("--distinct", type=int, default=64)
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=200, help="how far to look for the round")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if min(args.chains, args.distinct) < 2 or min(args.repetitions, args.rounds) < 1:
        parser.error("give two chains or more, and one repetition and one round or more")
    versions = {"old": Version(args.old), "new": Version(args.new)}
    old, new = versions.values()
    assert old.emitted["module_sha256"] != new.emitted["module_sha256"], "OLD and NEW hold the same module"
    assert old.names == new.names and old.data == new.data and old.spec == new.spec, "not one model and one setting"

    states, number, asking, quiet = round_with_both(old, starts(old, args.distinct, args.seed), args.rounds)
    chosen = {"quiet": np.resize(quiet, args.chains)}
    chosen["one"] = np.append(chosen["quiet"][:-1], asking[0])
    batches = {name: jax.tree.map(lambda x, lanes=lanes: x[lanes], states) for name, lanes in chosen.items()}

    result = dict(device=str(jax.devices()[0]), platform=jax.default_backend(), jax=jax.__version__,
                  chains=args.chains, distinct=args.distinct, round=number, asking=len(asking), quiet=len(quiet),
                  halo_rows={name: int(old.at(batch, "halo_size").max()) for name, batch in batches.items()},
                  versions={name: version.emitted for name, version in versions.items()}, compile_seconds={},
                  first_seconds={}, round_seconds={}, load=[])
    compiled, carries, ends = {}, {}, {}
    for name, version in versions.items():
        begin = jax.jit(version.method.begin_quorum)
        for case, batch in batches.items():
            carries[name, case] = jax.block_until_ready(begin(batch, args.chains, quorum_thresholds()))
        start = perf_counter()
        compiled[name] = jax.jit(version.method.round_quorum).lower(carries[name, "quiet"]).compile()
        result["compile_seconds"][name] = perf_counter() - start
        for case in batches:
            start = perf_counter()
            ends[name, case] = jax.block_until_ready(compiled[name](carries[name, case]))
            result["first_seconds"][f"{name} {case}"] = perf_counter() - start
    for case, batch in batches.items():
        after = ends["new", case].states
        assert int(ends["new", case].rounds) == 1, f"the round of `{case}` did not run"
        changes = sum(old.at(after, n) - old.at(batch, n) for n in ("centering_updates", "centering_rejections"))
        assert changes.sum() == (case == "one"), f"{changes.sum()} chains changed their centring in `{case}`"
        result.setdefault("largest_gap", {})[case] = compared(old, ends["old", case].states, after)
        result.setdefault("evaluations", {})[case] = int((old.at(after, "evaluations")
                                                          - old.at(batch, "evaluations")).sum())
    for _ in range(args.repetitions):
        result["load"].append(os.getloadavg()[0])
        for (name, case), carry in carries.items():
            start = perf_counter()
            jax.block_until_ready(compiled[name](carry))
            result["round_seconds"].setdefault(f"{name} {case}", []).append(perf_counter() - start)
    args.output.write_text(json.dumps(result, indent=1) + "\n")

    print(f"{result['device']}, {args.chains} chains, round {number}, halo rows {result['halo_rows']}, "
          f"load {min(result['load']):.1f} to {max(result['load']):.1f}")
    print("compile seconds", {name: round(s, 2) for name, s in result["compile_seconds"].items()})
    print("evaluations", result["evaluations"], "largest gap between the versions", result["largest_gap"])
    for name, seconds in result["round_seconds"].items():
        print(f"{name:10s} least {min(seconds):.4f} s  median {np.median(seconds):.4f} s  most {max(seconds):.4f} s")


if __name__ == "__main__":
    main()
