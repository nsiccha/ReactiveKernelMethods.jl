"""Time one round of two versions of an emitted warm-up that adapts its centring.

usage: centring_round.py OLD NEW OUT.json [--chains 256] [--distinct 64] [--repetitions 20] [--seed 1]

OLD and NEW are directories that `emit_centring.jl` wrote under two versions of RKM, for one model and one setting.
Two batches are timed. Every chain starts with rows in its halo and makes at least one evaluation:

  quiet  no chain asks for the step between rounds
  one    the last chain asks for it, and every other one is a chain of `quiet`

OLD's module runs DISTINCT chains until a round after which some of them ask and some do not. The states before that
round are the chains of both batches, repeated up to CHAINS. Compare the whole quorum carry before timing, including
validity, flags and stream keys. Report accepted and rejected moves separately, and count the work of unfinished trees.

Each `round_quorum` is compiled once per version and warmed up on each batch. Run the four cases in alternating
order REPETITIONS times, each from its own unchanged start. Record the host load with every repetition.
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

# As in test/warmuphmc_log_density.py, relative to the reference magnitude or one, whichever is larger.
TOLERANCE = 1e-7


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
        if not any(field["name"] == "chain_key" and field["kind"] == "stream_key" for field in self.spec):
            raise ValueError(f"{directory} needs stream keys")

    def at(self, states, name):
        return np.asarray(states[0][self.names.index(name)])

    def spent(self, states):
        # A transition charges its evaluations to the total only when it finishes.
        return self.at(states, "evaluations") + np.where(
            self.at(states, "in_transition"), self.at(states, "n_states"), 0)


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

    @jax.jit
    def run(batch):
        # Read the common loop bound inside the trace, just as the emitted batch does.
        evaluations = batch[0][count][0]
        return jax.vmap(lambda s: method.run(method.WRITERS[count](s, evaluations)))(batch)

    step = jax.jit(jax.vmap(lambda s: jax.lax.cond(s[0][flag], method.between, lambda s: s, s)))
    for number in range(1, limit + 1):
        after = run(states)
        asks = np.asarray(after[0][flag])
        eligible = ((version.at(states, "halo_size") > 0) & (version.at(after, "halo_size") > 0)
                    & (version.spent(after) > version.spent(states)) & (version.at(after, "phase") <= 3))
        asking, quiet = np.flatnonzero(eligible & asks), np.flatnonzero(eligible & ~asks)
        if asking.size and quiet.size:
            return states, after, number, asking, quiet
        states = step(after)
    raise RuntimeError(f"no round of the first {limit} has chains that ask for the step beside chains that do not")


def compared(names, reference, candidate):
    """Compare distinct modules' named tuples by field, including the validity mask and quorum metadata."""
    def fields(carry):
        values, valid = carry.states
        return {**carry._asdict(), "states": (dict(zip(names, values, strict=True)), valid)}

    left, right = fields(reference), fields(candidate)
    if jax.tree.structure(left) != jax.tree.structure(right):
        raise ValueError("the quorum carries have different structures")
    gap = 0.0
    for (path, a), b in zip(jax.tree.leaves_with_path(left), jax.tree.leaves(right), strict=True):
        x, y = np.asarray(a), np.asarray(b)
        label = jax.tree_util.keystr(path)
        if x.dtype != y.dtype or x.shape != y.shape:
            raise ValueError(f"{label} differs in type or shape")
        if x.dtype.kind != "f":
            np.testing.assert_array_equal(x, y, err_msg=label)
            continue
        finite = np.isfinite(x)
        # assert_array_equal distinguishes the signs of infinity and requires matching NaN positions.
        np.testing.assert_array_equal(x[~finite], y[~finite], err_msg=label)
        np.testing.assert_array_equal(finite, np.isfinite(y), err_msg=label)
        scale = np.maximum(np.abs(x[finite]), 1.0)
        difference = float(np.max(np.abs(x[finite] - y[finite]) / scale, initial=0.0))
        if difference > TOLERANCE:
            raise ValueError(f"{label} scaled difference {difference} exceeds {TOLERANCE}")
        gap = max(gap, difference)
    return gap


def work(version, case, start, end, before_step):
    """Validate each lane against the same round run without the between-round step."""
    if (bool(start.finished) or bool(start.pending) or int(start.rounds) != 0
            or bool(end.finished) or not bool(end.pending) or int(end.rounds) != 1):
        raise ValueError(f"{case} must advance one round and await judgment")
    at = version.at
    before, after = start.states, end.states
    halo = at(before, "halo_size")
    rows = at(before_step, "halo_size")
    asked = np.zeros_like(halo, dtype=bool)
    asked[-1] = case == "one"
    np.testing.assert_array_equal(at(before, "transport_pending"), False)
    np.testing.assert_array_equal(at(before_step, "transport_pending"), asked)
    np.testing.assert_array_equal(at(after, "transport_pending"), False)
    np.testing.assert_array_equal(at(after, "halo_size"), np.where(asked, 0, rows))
    np.testing.assert_array_equal(at(after, "chain_key"), at(before, "chain_key"))
    spent = version.spent(after) - version.spent(before)
    np.testing.assert_array_equal(version.spent(after), version.spent(before_step))
    if np.any((halo <= 0) | (rows <= 0) | (spent <= 0) | (spent > at(before, "segment_evaluations"))):
        raise ValueError(f"{case} invalid work per lane: halo {halo} -> {rows}, evaluations {spent}")
    accepted = at(after, "centering_updates") - at(before, "centering_updates")
    rejected = at(after, "centering_rejections") - at(before, "centering_rejections")
    changed = np.any(at(after, "control") != at(before, "control"), axis=1)
    np.testing.assert_array_equal(accepted, changed.astype(int))
    np.testing.assert_array_equal(rejected, (asked & ~changed).astype(int))
    np.testing.assert_array_equal(accepted + rejected, asked.astype(int))
    return dict(accepted=int(accepted.sum()), rejected=int(rejected.sum()), evaluations=int(spent.sum()),
                evaluations_per_lane=spent.tolist(), halo_start=halo.tolist(), halo_before_step=rows.tolist(),
                halo_end=at(after, "halo_size").tolist())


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
    parser.add_argument("--platform", choices=("cpu", "gpu"), help="refuse a different backend")
    args = parser.parse_args()
    if min(args.chains, args.distinct) < 2 or min(args.repetitions, args.rounds) < 1:
        parser.error("give two chains or more, and one repetition and one round or more")
    if args.platform and args.platform != jax.default_backend():
        parser.error(f"expected {args.platform}, got {jax.default_backend()}")
    versions = {"old": Version(args.old), "new": Version(args.new)}
    old, new = versions.values()
    if old.emitted["module_sha256"] == new.emitted["module_sha256"]:
        parser.error("OLD and NEW hold the same module")
    if old.names != new.names or old.data != new.data or old.spec != new.spec:
        parser.error("the versions need the same model data and state description")

    initial = starts(old, args.distinct, args.seed)
    states, before_step, number, asking, quiet = round_with_both(old, initial, args.rounds)
    chosen = {"quiet": np.resize(quiet, args.chains)}
    chosen["one"] = np.append(chosen["quiet"][:-1], asking[0])
    batches = {name: jax.tree.map(lambda x, lanes=lanes: x[lanes], states) for name, lanes in chosen.items()}

    result = dict(device=str(jax.devices()[0]), platform=jax.default_backend(), jax=jax.__version__,
                  device_kind=jax.devices()[0].device_kind, seed=args.seed, repetitions=args.repetitions,
                  chains=args.chains, distinct=args.distinct, round=number, asking=len(asking), quiet=len(quiet),
                  lanes={case: lanes.tolist() for case, lanes in chosen.items()},
                  versions={name: version.emitted for name, version in versions.items()},
                  tolerance=TOLERANCE, largest_gap={}, work={}, lower_seconds={}, compile_seconds={},
                  first_seconds={}, round_seconds={}, load=[])
    compiled, carries, ends = {}, {}, {}
    for name, version in versions.items():
        begin = jax.jit(version.method.begin_quorum)
        for case, batch in batches.items():
            carries[name, case] = jax.block_until_ready(begin(batch, args.chains, quorum_thresholds()))
        start = perf_counter()
        lowered = jax.jit(version.method.round_quorum).lower(carries[name, "quiet"])
        result["lower_seconds"][name] = perf_counter() - start
        start = perf_counter()
        compiled[name] = lowered.compile()
        result["compile_seconds"][name] = perf_counter() - start
        for case in batches:
            start = perf_counter()
            ends[name, case] = jax.block_until_ready(compiled[name](carries[name, case]))
            result["first_seconds"][f"{name} {case}"] = perf_counter() - start
    for case, lanes in chosen.items():
        if compared(old.names, carries["old", case], carries["new", case]) != 0:
            raise ValueError(f"{case} starts differ")
        expected = jax.tree.map(lambda x: x[lanes], before_step)
        reference = work(old, case, carries["old", case], ends["old", case], expected)
        if work(new, case, carries["new", case], ends["new", case], expected) != reference:
            raise ValueError(f"{case} versions did different work")
        result["work"][case] = reference
        result["largest_gap"][case] = compared(old.names, ends["old", case], ends["new", case])
        print(case, "evaluations", reference["evaluations"], "accepted", reference["accepted"],
              "rejected", reference["rejected"], "largest scaled gap", result["largest_gap"][case], flush=True)

    order = [(name, case) for case in batches for name in versions]
    for repeat in range(args.repetitions):
        result["load"].append(os.getloadavg()[0])
        for name, case in (order if repeat % 2 == 0 else reversed(order)):
            start = perf_counter()
            jax.block_until_ready(compiled[name](carries[name, case]))
            result["round_seconds"].setdefault(f"{name} {case}", []).append(perf_counter() - start)
    args.output.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")

    print(f"{result['device']}, {args.chains} chains, round {number}, "
          f"load {min(result['load']):.1f} to {max(result['load']):.1f}")
    for field in ("lower_seconds", "compile_seconds", "first_seconds"):
        print(field, {name: round(s, 4) for name, s in result[field].items()})
    for name, seconds in result["round_seconds"].items():
        print(f"{name:10s} least {min(seconds):.4f} s  median {np.median(seconds):.4f} s  most {max(seconds):.4f} s")


if __name__ == "__main__":
    main()
