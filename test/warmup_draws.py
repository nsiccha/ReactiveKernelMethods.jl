"""The warm-ups whose draws are kernels, emitted to JAX, against the interpreter.

Usage: python test/warmup_draws.py <directory written by test/warmup_draws.jl>

Each case is a module, a chain's first state and its state after some rounds
of the Julia interpreter. The module's only bound function is the target. Its
rounds must end in the interpreter's state: keys, counts and flags exactly, and
floating-point values to a scaled deviation of 1e-7 (the two compilers round
differently). A case with a spec starts from the state that
``rkm_warmuphmc.warmuphmc_state`` builds from it and an integer key. The dense
chain has two keys: the builder gives the two that Julia's state has, and
refuses to build the chain from one. It refuses the same warm-up with the
default draws, whose keys are JAX keys, in the same words, and the state that a
dense bundle builds has two keys. The dense chain's first transition takes the
target's value and gradient at the start from the state: the builder is given
both and refuses the chain without them.

The dense chain's momentum factor is computed anew where the metric changed. A
batch of chains must factor only at an evaluation where one of its chains has a
new metric, and each chain must end where it ends by itself. The factorizations
that run are counted, for the factor's kernel in both modes of the runtime checks
and for the batch's rounds.

A ``Float32`` case, where the directory has one, starts from the builder's
state too. The builder gives the chain's own key as the 64-bit integer and the
keys that a round computes as typed JAX keys, which is how a ``float32`` module
holds a key that a fold made. What the module does with that state is written
to ``float32_answers.json``, and Julia's test holds that it agrees with the
interpreter. Where JAX refuses the state, the answer has JAX's words and the
statements of the module's text at which they were raised.
Put RKM's ``python`` directory on PYTHONPATH.
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import importlib.util
import json
import traceback
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from module_frames import refusal
from rkm_jax import load_module
from rkm_state import quorum_thresholds
from rkm_bundle import ExportBundle
from rkm_checks import Checks
from rkm_warmuphmc import stream_fold, stream_key, transition_key, warmuphmc_state

ROOT = Path(__file__).resolve().parents[1]

DTYPES = {"Float64": jnp.float64, "Float32": jnp.float32, "Int64": jnp.int64, "Bool": jnp.bool_}


def value(entry):
    if "tuple" in entry:
        return tuple(value(v) for v in entry["tuple"])
    data = entry.get("values", entry.get("value"))
    convert = lambda v: {"nan": np.nan, "inf": np.inf, "-inf": -np.inf}.get(v, v) if isinstance(v, str) else v
    data = [convert(v) for v in data] if isinstance(data, list) else convert(data)
    array = jnp.asarray(data, dtype=DTYPES[entry["dtype"]])
    return array.reshape(tuple(entry["shape"])) if "shape" in entry else array


def refused(build, words):
    """The message of the ValueError that ``build`` must raise, which holds ``words``."""
    try:
        build()
    except ValueError as error:
        assert words in str(error), f"refused in other words: {error}"
        return str(error)
    raise AssertionError(f"built a state that must be refused with: {words}")


def check_jax_keys(case):
    """The keys of the case's warm-up with the default draws, which are JAX keys: what the builder refuses."""
    def build(**keys):
        # The refusals come before the module is asked for anything.
        return warmuphmc_state(None, case["native_spec"], **keys, position=case["position"],
                               inverse_mass=case["inverse_mass"], dtype=jnp.float64)

    refused(lambda: build(key=17), "`key` is an integer, the key of a stream, and this method reads a JAX key")
    refused(lambda: build(key=jnp.asarray(17)), "this method reads a JAX key")
    key = jax.random.key(17)
    if "sampling_key" not in case:
        refused(lambda: build(key=key, sampling_key=jax.random.key(1)), "leave `sampling_key` out")
        return
    # Up to 0.1.95 the builder gave this chain `key` for both of its keys, so sampling transition t drew the
    # random numbers of warm-up transition t.
    words = refused(lambda: build(key=key), "sampling_key=jax.random.fold_in(key, 0)")
    assert "`sampling_key` is missing" in words, words
    refused(lambda: build(key=key, sampling_key=17), "`sampling_key` is an integer, the key of a stream")
    # With its two keys the chain still lacks the target's value at its start.
    refused(lambda: build(key=key, sampling_key=jax.random.fold_in(key, 0)), "`logdensity` and `gradient` are missing")


def check_bundle_keys():
    """The state that a dense bundle builds with JAX keys: its two parts share no transition's key."""
    bundle = ExportBundle(ROOT / "test/generated/orchestration/fixed_dense-Float64", kind="fixed_dense",
                          chains=2, draws=5, warmup=20, max_tree_depth=3)
    prepared = bundle.prepare(dict(shift=np.zeros(3), scale=np.array([1.0, 2.0, 0.5])))
    values = bundle.template(prepared, 5)[0]
    chain, sampling = (values[bundle.module.QUANTITIES.index(name)] for name in ("chain_key", "sampling_key"))
    words = lambda root, t: tuple(np.asarray(jax.random.key_data(transition_key(root, t))).tolist())
    # Both parts count their transitions from 1.
    warmup, draws = ({words(root, t) for t in range(1, 41)} for root in (chain, sampling))
    assert len(warmup) == len(draws) == 40 and not warmup & draws, "the draws reuse the warm-up's keys"


def check_keys(case, method, built, build):
    """The keys of the state that the builder gave: one for the diagonal chain, two for the dense one."""
    read = lambda name: int(built[0][method.QUANTITIES.index(name)])
    assert read("chain_key") == case["key"]
    # A key of the other kind is refused by name, before the module is asked for anything.
    refused(lambda: build(key=jax.random.key(0)), "`key` is a JAX key, and this method draws from a stream")
    refused(lambda: build(key=1.5), "whose key is an integer")
    check_jax_keys(case)
    if "sampling_key" not in case:
        # A chain with one key takes no second one. It evaluates the target at its start, so it takes no value
        # of the target either.
        refused(lambda: build(sampling_key=1), "leave `sampling_key` out")
        refused(lambda: build(logdensity=0.0, gradient=jnp.zeros(3)), "leave `logdensity` and `gradient` out")
        refused(lambda: build(gradient=jnp.zeros(3)), "leave `logdensity` and `gradient` out")
        return
    refused(lambda: build(sampling_key=jax.random.key(1)), "`sampling_key` is a JAX key")
    # The dense chain's first transition takes the target's value and gradient at the start from the state.
    # The builder does not hold the target, so it refuses the chain without both, and with one of them.
    words = refused(lambda: build(sampling_key=case["sampling_key"], logdensity=None, gradient=None),
                    "`logdensity` and `gradient` are missing")
    assert "jax.value_and_grad" in words and "at `position`" in words, words
    refused(lambda: build(sampling_key=case["sampling_key"], gradient=None), "`gradient` is missing")
    refused(lambda: build(sampling_key=case["sampling_key"], gradient=jnp.zeros(2)),
            "gradient must match the exported dimension")
    # Julia's two keys. In 0.1.95 the builder gave the dense chain one integer for both.
    chain, sampling = read("chain_key"), read("sampling_key")
    assert sampling == case["sampling_key"], (sampling, case["sampling_key"])
    assert sampling == int(stream_fold(case["key"], 0)), "the second key is the first with 0 folded in"
    assert chain != sampling
    # Transition t of either part draws every one of its random numbers under
    # its part's key with t folded in: the two parts share no transition's key.
    for t in range(1, 9):
        assert int(stream_fold(chain, t)) != int(stream_fold(sampling, t)), t
    # The fold is ReactiveKernels' `random_fold`, number for number, and a key
    # from 2**63 is the key with its bits, as in Julia.
    for row in case["folds"]:
        key, data = int(row["key"]), int(row["data"])
        assert int(stream_key(key)) == row["bits"], row
        assert int(stream_fold(key, data)) == row["fold"], row
    assert int(stream_key(2**64 - 1)) == -1 and int(stream_key(2**63)) == -2**63
    assert int(stream_key(np.uint64(2**64 - 1))) == -1
    late = build(key=2**64 - 1 - 16, sampling_key=2**63)
    assert int(late[0][method.QUANTITIES.index("chain_key")]) == -17
    assert int(late[0][method.QUANTITIES.index("sampling_key")]) == -2**63
    # From one key the builder builds no dense chain, and its words give the advice.
    refused(build, "sampling_key=rkm_warmuphmc.stream_fold(key, 0)")


def target(case):
    """The test's target in the case's floating-point type."""
    scales = jnp.asarray(case["scales"], dtype=DTYPES[case.get("float", "Float64")])

    # The native target's own formulas (test/warmuphmc_targets.jl), so both sides round alike.
    def value_and_gradient(q, control):
        return -jnp.sum((q / scales) ** 2) / 2, -q / scales ** 2

    return value_and_gradient


def loaded(name, directory):
    spec = importlib.util.spec_from_file_location(f"warmup_draws_{name}", directory / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bound(case, directory):
    """The case's emitted module with the test's target bound, in the case's floating-point type."""
    return loaded(case["name"], directory).bind(value_and_gradient=target(case))


def advance(method, state, rounds):
    run = jax.jit(method.run)
    for _ in range(rounds):
        state = run(state)
    return state


def plain(x):
    """A carried value as NumPy holds it. A typed key of a 32-bit module is the 64-bit integer of its two words."""
    if jnp.issubdtype(x.dtype, jax.dtypes.prng_key):
        words = np.asarray(jax.random.key_data(x)).astype(np.uint64)
        return ((words[..., 0] << np.uint64(32)) | words[..., 1]).astype(np.int64)
    return np.asarray(x)


def compare(method, state, final, tolerance=1e-7):
    """The carried values against the interpreter's: how many, the largest scaled deviation, the names that differ."""
    checked, worst, failures = 0, 0.0, []
    for quantity, expected in final.items():
        got = jax.tree.map(plain, state[0][method.QUANTITIES.index(quantity)])
        want = jax.tree.map(np.asarray, value(expected))
        for g, w in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
            if g.dtype.kind == "f":
                both = np.isfinite(g) & np.isfinite(w)
                error = float(np.max(np.where(both, np.abs(g - w) / np.maximum(np.abs(w), 1.0), 0.0), initial=0.0))
                worst = max(worst, error)
                ok = error <= tolerance and np.array_equal(np.isfinite(g), np.isfinite(w))
            else:
                ok = g.dtype == w.dtype and np.array_equal(g, w)
            if not ok:
                failures.append(quantity)
            checked += 1
    return checked, worst, failures


@contextmanager
def counted_factorizations():
    """A function that calls another and gives its result and how many factorizations ran.

    The count is of the programs traced inside this context. A run for a whole
    batch counts once, because the callback is given nothing that a map batches.
    """
    ran, factorize = [], jnp.linalg.cholesky

    def counted(*args, **kwargs):
        jax.debug.callback(lambda: ran.append(None))
        return factorize(*args, **kwargs)

    def count(function, *args):
        jax.effects_barrier()
        ran.clear()
        result = jax.block_until_ready(function(*args))
        jax.effects_barrier()
        return result, len(ran)

    with patch.object(jnp.linalg, "cholesky", counted):
        yield count


def check_batch(case, directory):
    """A batch factors a metric only where one of its chains has a new one, in both modes of the checks."""
    metric, old, new = (value(case["batch"][name]) for name in ("metric", "old", "new"))
    flags = ([False] * 4, [False, True, False, False], [True] * 4)
    with counted_factorizations() as count:
        for mode in ("raise", "checkify"):
            module = loaded(f"factor_{mode}", directory)
            checks = Checks.of(module)
            assert checks.mode == mode, checks.mode
            refresh = checks.compiled(checks.lanes(module.refresh, in_axes=(None, None, 0)))
            for changed in flags:
                got, ran = count(refresh, metric, old, jnp.array(changed))
                assert ran == any(changed), (mode, changed, ran)
                for factor, renewed in zip(got, changed, strict=True):
                    np.testing.assert_allclose(factor, new if renewed else old, rtol=1e-12, atol=1e-12,
                                               err_msg=f"{mode}, {changed}")

        # Whole rounds of two chains, each against the interpreter's.
        batch = loaded("dense_batch", directory).bind(value_and_gradient=target(case))
        checks, chains = Checks.of(batch), case["batch"]["chains"]
        states = [batch.initialize(**{n: value(v) for n, v in chain["initial"].items()}) for chain in chains]
        states = jax.tree.map(lambda *x: jnp.stack(x), *states)
        run = checks.compiled(checks.lanes(batch.run))
        counts = []
        for _ in range(case["rounds"]):
            states, ran = count(run, states)
            counts.append(ran)
    for lane, chain in enumerate(chains):
        checked, worst, failures = compare(batch, jax.tree.map(lambda x: x[lane], states), chain["final"])
        assert not failures, f"chain {lane} of the batch: {len(failures)} of {checked} values differ: {failures[:20]}"
    # Both chains factor their first metric at the first evaluation. Each has one new metric after that, at
    # the end of its slow window.
    assert counts[0] == 1 and 1 <= sum(counts[1:]) <= 2, counts
    print(f"dense, two chains in a batch: factorizations in each round {counts}")


def check_partial_dense(method, state, step):
    """The first round must set the average before the first fit can run."""
    index = method.QUANTITIES.index
    state = method.WRITERS[index("segment_evaluations")](state, jnp.int64(1))
    assert float(state[0][index("average_step")]) != step
    after = advance(method, state, 1)[0]
    assert int(after[index("max_depth")]) > 1
    expected = {"evaluations": 1, "in_transition": True, "transitions": 0, "warmup_index": 0,
                "da_m": 0, "step_size": step, "average_step": step}
    for name, want in expected.items():
        np.testing.assert_array_equal(np.asarray(after[index(name)]), want, err_msg=name)


def check(case, directory):
    name = case["name"]
    method = bound(case, directory)
    state = method.initialize(**{n: value(v) for n, v in case["initial"].items()})
    if "spec" in case:
        # The package's loader builds the same first state from the exported spec and an integer key. For the
        # dense chain it is given the target's value and gradient at the start too.
        at_start = {}
        if "sampling_key" in case:
            density, gradient = target(case)(jnp.asarray(case["position"], dtype=jnp.float64), None)
            at_start = {"logdensity": density, "gradient": gradient}

        def build(**given):
            given = {"key": case["key"], **at_start, **given}
            return warmuphmc_state(method, case["spec"], **given, position=case["position"],
                                   inverse_mass=case["inverse_mass"], dtype=jnp.float64)

        built = build(sampling_key=case["sampling_key"]) if "sampling_key" in case else build()
        check_keys(case, method, built, build)
        if "step_size" in case:
            # Julia's `fixed_dense_state` takes the step size; the builder leaves the prototype's.
            write_step = method.WRITERS[method.QUANTITIES.index("step_size")]
            step = case["partial_step"]
            check_partial_dense(method, write_step(built, jnp.float64(step)), step)
            built = write_step(built, jnp.float64(case["step_size"]))
        for entry in case["spec"]:
            index = method.QUANTITIES.index(entry["name"])
            if entry["kind"] == "stream_key":
                assert built[0][index].dtype == jnp.int64, entry["name"]
        for quantity in ("chain_key", "sampling_key", "position", "inverse_mass", "step_size"):
            if quantity in method.QUANTITIES:
                index = method.QUANTITIES.index(quantity)
                np.testing.assert_array_equal(built[0][index], state[0][index], err_msg=quantity)
        # The interpreter's first state has the target at the start, which Julia computes where it is first read.
        for quantity in at_start:
            index = method.QUANTITIES.index(quantity)
            np.testing.assert_allclose(built[0][index], state[0][index], rtol=1e-12, atol=0, err_msg=quantity)
        state = built
    state = advance(method, state, case["rounds"])
    checked, worst, failures = compare(method, state, case["final"])
    if failures:
        raise AssertionError(f"{name}: {len(failures)} of {checked} carried values differ: {failures[:20]}")
    print(f"{name}: {checked} carried values agree with the interpreter after {case['rounds']} rounds; "
          f"largest scaled deviation {worst:.1e}")
    if name == "diagonal":
        check_search(case, directory)
        check_restart(case, directory)


def check_search(case, directory):
    """A stopped chain can still be in phase 2. Its discarded search must not prolong the mapped loop."""
    calls = []

    def flat(q, control):
        # The log ratio stays zero. With no mapped argument the callback counts one target
        # evaluation across the batch, including work whose result the branch discards.
        jax.debug.callback(lambda: calls.append(None))
        return jnp.zeros((), dtype=q.dtype), jnp.zeros_like(q)

    method = load_module(directory / f"{case['name']}.py").bind(value_and_gradient=flat)
    index = method.QUANTITIES.index
    begin, advance, single = map(jax.jit, (method.begin_quorum, method.round_quorum, method.run))

    def chain(key, limit, phase=2, verdict=0):
        state = warmuphmc_state(method, case["spec"], key=key, position=case["position"],
                                inverse_mass=case["inverse_mass"], dtype=jnp.float64)
        for name, value in (("segment_evaluations", 1), ("max_search_iterations", limit), ("phase", phase),
                            ("verdict", state[0][index("verdict")].at[0].set(verdict))):
            state = method.WRITERS[index(name)](state, jnp.asarray(value))
        return state

    def count(f, state):
        calls.clear()
        result = jax.block_until_ready(f(state))
        jax.effects_barrier()
        return result, len(calls)

    def run(limit, second):
        batch = jax.tree.map(lambda a, b: jnp.stack((a, b)), chain(17, limit), second)
        carry = begin(batch, 2, quorum_thresholds())
        after, work = count(advance, carry)
        assert int(after.rounds) == 1
        for i in range(2):
            alone, own = count(single, jax.tree.map(lambda x: x[i], carry.states))
            if i == 0:
                # The initial point, the first trial and one trial per iteration.
                assert own == 2 + limit, (limit, own)
                assert int(alone[0][index("search_iterations")]) == limit
                assert int(alone[0][index("phase")]) == 5
            got = jax.tree.map(lambda x: x[i], after.states)
            for x, y in zip(jax.tree.leaves(got), jax.tree.leaves(alone), strict=True):
                np.testing.assert_array_equal(x, y)
        return work

    # Subtract work outside the loop, which includes the initial trial even at a limit of zero.
    baseline = run(0, chain(18, 0))
    for limit, second, expected in ((1, chain(18, 12), 12), (1, chain(18, 12, phase=5), 1),
                                    (1, chain(18, 12, verdict=4), 1), (0, chain(18, 12, verdict=4), 0)):
        passes = run(limit, second) - baseline
        assert passes == expected, (limit, passes, expected)


def check_restart(case, directory):
    """Run a fresh search after a window ends while another chain is inside a NUTS tree."""
    calls = []
    gaussian = target(case)

    def counted(q, control):
        jax.debug.callback(lambda: calls.append(None))
        return gaussian(q, control)

    method = loaded(case["name"], directory).bind(value_and_gradient=counted)
    index = method.QUANTITIES.index
    begin, advance, single = map(jax.jit, (method.begin_quorum, method.round_quorum, method.run))

    def get(state, name):
        return state[0][index(name)]

    def put(state, **settings):
        for name, value in settings.items():
            state = method.WRITERS[index(name)](state, jnp.asarray(value, dtype=get(state, name).dtype))
        return state

    def chain(key):
        state = warmuphmc_state(method, case["spec"], key=key, position=case["position"],
                                inverse_mass=case["inverse_mass"], dtype=jnp.float64)
        return put(state, segment_evaluations=1, stepsize_adaptation_limit=1)

    def count(f, state):
        jax.effects_barrier()
        calls.clear()
        result = jax.block_until_ready(f(state))
        jax.effects_barrier()
        return result, len(calls)

    # A one-evaluation budget makes the first completed tree end a window.
    # A limit of one means that the chain searches again after the restart.
    restart = put(chain(17), window_budget=1, thin=1, variance_cond_target=1., window_step=0.125)
    for _ in range(7):  # At depth three there are at most seven leaves.
        restart = single(restart)
        if int(get(restart, "restarts")):
            break
    assert int(get(restart, "restarts")) == 1 and int(get(restart, "phase")) == 2
    assert float(get(restart, "window_step")) == 0.125
    partial = chain(18)
    for _ in range(7):
        partial = single(partial)
        if bool(get(partial, "in_transition")):
            break
    assert bool(get(partial, "in_transition"))

    def together(first):
        batch = jax.tree.map(lambda a, b: jnp.stack((a, b)), first, partial)
        after, work = count(advance, begin(batch, 2, quorum_thresholds()))
        return after.states, work

    _, baseline = together(put(restart, max_search_iterations=0))
    batch, work = together(restart)
    for i, state in enumerate((restart, partial)):
        alone, own = count(single, state)
        if i == 0:
            trials = int(get(alone, "search_iterations"))
            assert trials > 0 and int(get(alone, "phase")) != 5
            assert own == 3 + trials and work - baseline == trials, (own, work, baseline, trials)
            assert float(get(alone, "previous_window_step")) == 0.125
            assert get(alone, "window_step") == get(alone, "initial_step")
            assert get(alone, "key") == stream_fold(17, int(get(alone, "transitions")) + 1)
        else:
            assert own == 1 and get(alone, "key") == get(partial, "key")
        got = jax.tree.map(lambda x: x[i], batch)
        for x, y in zip(jax.tree.leaves(got), jax.tree.leaves(alone), strict=True):
            if np.issubdtype(x.dtype, np.floating):
                np.testing.assert_allclose(x, y, rtol=1e-10, atol=1e-12)
            else:
                np.testing.assert_array_equal(x, y)
    print(f"restart and unfinished tree: {trials} search iterations, {work} mapped calls, {baseline} at zero")


def typed_key(bits):
    """A 64-bit key as a 32-bit module holds what a fold gives: one of JAX's typed keys, high word first."""
    bits = int(bits) % 2**64
    return jax.random.wrap_key_data(jnp.asarray([bits >> 32, bits & 0xFFFFFFFF], dtype=jnp.uint32),
                                    impl="threefry2x32")


def float32_answers(case, directory):
    """What a ``Float32`` module does with the state that ``warmuphmc_state`` gives it.

    The state has the chain's own key as the 64-bit integer, and each key that a round computes as a typed JAX
    key of the same bits, which a 32-bit module's ``random_fold`` returns. The answer is ``agrees`` or
    ``differs`` (against the interpreter, after the case's rounds) or ``refused``, where JAX does not take the
    state for its types.
    """
    method = bound(case, directory)
    state = warmuphmc_state(method, case["spec"], key=case["key"], position=case["position"],
                            inverse_mass=case["inverse_mass"], dtype=jnp.float32)
    for entry in case["spec"]:
        if entry["kind"] != "stream_key":
            continue
        held = state[0][method.QUANTITIES.index(entry["name"])]
        if entry["name"] in ("chain_key", "sampling_key"):
            assert held.dtype == jnp.int64 and int(held) == int(stream_key(case["key"])), entry["name"]
        else:
            assert jnp.issubdtype(held.dtype, jax.dtypes.prng_key), entry["name"]
            np.testing.assert_array_equal(jax.random.key_data(held), jax.random.key_data(typed_key(case["key"])),
                                          err_msg=entry["name"])
    try:
        state = advance(method, state, case["rounds"])
    except Exception as error:  # the module's rounds alone run here, as for the cases that must agree
        return {"built": {"outcome": "refused", "words": refusal(error, directory / f"{case['name']}.py")}}
    checked, worst, failures = compare(method, state, case["final"], case["tolerance"])
    return {"built": {"outcome": "differs" if failures else "agrees",
                      "words": f"{len(failures)} of {checked} carried values differ after {case['rounds']} rounds"
                               f"{': ' + ', '.join(failures[:20]) if failures else ''}; "
                               f"largest scaled deviation {worst:.1e}"}}


def main(directory):
    directory = Path(directory)
    for case in json.loads((directory / "cases.json").read_text()):
        check(case, directory)
        if "batch" in case:
            check_batch(case, directory)
    check_bundle_keys()
    # The script's exit is the verdict on the cases above alone. What the
    # `Float32` case does is written for Julia's test, which holds it.
    case = directory / "float32.json"
    if case.exists():
        try:
            answers = float32_answers(json.loads(case.read_text()), directory)
        except Exception:
            answers = {"built": {"outcome": "fault", "words": traceback.format_exc()[-2000:]}}
        (directory / "float32_answers.json").write_text(json.dumps(answers))


if __name__ == "__main__":
    main(sys.argv[1])
