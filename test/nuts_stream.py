"""The NUTS entries that draw from a stream, emitted to JAX, against Julia.

Usage: python test/nuts_stream.py <directory written by test/nuts_stream.jl>

The caller gives one integer for each chain and the number of a transition,
and the module makes every random number itself. Julia's numbers come from a
method that reads its variates as tapes. Counts and flags must be equal, and
floating-point values equal to a scaled deviation of 1e-9 (the two compilers
round differently).

- One transition (``rkm_nuts.bind_nuts``): a chain in which each step gives
  the number of the next, and what the step refuses: before it runs, and
  compiled, where only the program knows the number.
- Two segments of transitions, the second from what the first returned.
- The one-step entry in a caller that is mapped over chains
  (``rkm_checks.lanes``, a ``jax.vmap``). Each chain has its own key and its
  own transition, and their trees end at different rounds. The time of a round
  is printed, beside that of the same chains with tapes.
- The step-size search, whose momentum is the draw under number 0.
- A ``Float32`` module, where Julia emitted one with the package's refusal set
  aside. It is not among the cases that must agree: what became of it is
  written to ``single.json`` for Julia's test to report.
Put RKM's ``python`` directory on PYTHONPATH.
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import importlib.util
import json
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from same_shape import equal

from rkm_checks import compiled, lanes
from rkm_nuts import bind_nuts

DTYPES = {"Float64": np.float64, "Float32": np.float32, "Int64": np.int64, "Bool": np.bool_}
STATE = ("position", "logdensity", "gradient")


def value(entry):
    if "tuple" in entry:
        return tuple(value(v) for v in entry["tuple"])
    # Julia writes an infinite number as a word that `float` reads.
    data = entry["values"]
    data = [float(v) if isinstance(v, str) else v for v in data] if isinstance(data, list) else data
    array = np.asarray(float(data) if isinstance(data, str) else data, dtype=DTYPES[entry["dtype"]])
    return array.reshape(tuple(entry["shape"])) if "shape" in entry else array


def load(directory, name):
    spec = importlib.util.spec_from_file_location(f"nuts_stream_{name}", directory / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def by_name(result, fields):
    """The values of a record that a module returns: a dict, whose keys ``jax.jit`` sorts."""
    assert set(result) == set(fields), (list(result), list(fields))
    return {name: result[name] for name in fields}


def differences(got, expected, tolerance):
    """The names of the values that differ from Julia's."""
    names = []
    for name, entry in expected.items():
        if "tuple" in entry:
            fields = entry.get("fields", range(len(entry["tuple"])))
            have = got[name] if isinstance(got[name], dict) else dict(zip(fields, got[name], strict=True))
            want = dict(zip(fields, entry["tuple"], strict=True))
            if have.keys() != want.keys() or differences(have, want, tolerance):
                names.append(name)
            continue
        want, have = value(entry), np.asarray(got[name])
        same = have.shape == want.shape and (
            np.allclose(have, want, rtol=tolerance, atol=tolerance) if want.dtype.kind == "f"
            else np.array_equal(have, want))
        if not same:
            names.append(name)
    return names


def chain(step, case, tolerance):
    """A chain from its first transition on. The caller folds no key and counts nothing."""
    start = {name: value(entry) for name, entry in case["start"].items()}
    state, transition = {name: start[name] for name in STATE}, 1
    for number, expected in enumerate(case["expected"], start=1):
        equal(transition, number, err_msg="transition")
        out = step(case["chain_key"], transition, *(state[name] for name in STATE), start["step_size"],
                   start["inverse_mass"], start["control"])
        wrong = differences(out, expected, tolerance)
        if wrong:
            return number, wrong
        state, transition = {name: out[name] for name in STATE}, out["transition"]
    return int(transition) - 1, []


def refused(call, words):
    try:
        call()
    except ValueError as error:
        assert words in str(error), f"refused in other words: {error}"
        return
    raise AssertionError(f"ran where it must refuse with: {words}")


def check_refusals(step, case):
    start = {name: value(entry) for name, entry in case["start"].items()}

    def call(chain_key=17, transition=1):
        return lambda: step(chain_key, transition, *(start[name] for name in STATE), start["step_size"],
                            start["inverse_mass"], start["control"])

    # A chain's key is one integer, and neither a key of JAX nor a number that would be cut.
    for key in (jax.random.key(17), jax.random.PRNGKey(17), 1.5, np.arange(2)):
        refused(call(chain_key=key), "chain_key must be one integer")
    for number in (1.0, np.arange(1, 3), True):
        refused(call(transition=number), "transition must be one integer")
    for number in (0, -3, np.int64(0), jnp.asarray(0)):
        refused(call(transition=number), "transition counts a chain's transitions from 1")
    # Without 64-bit integers there is no such key, whether it is Python's or an array.
    jax.config.update("jax_enable_x64", False)
    try:
        for key in (17, np.asarray(17)):
            refused(call(chain_key=key), "needs JAX's 64-bit mode")
    finally:
        jax.config.update("jax_enable_x64", True)


def settled(call):
    """The result of a call, with every callback of its program done."""
    result = jax.block_until_ready(call())
    jax.effects_barrier()
    return result


def fails(call, words):
    """A check that fails while a compiled program runs. Its type is that of the program's mode."""
    try:
        settled(call)
    except Exception as error:
        assert words in str(error), f"failed in other words: {error}"
    else:
        raise AssertionError(f"ran where it must fail with: {words}")
    # The callback's error can wait at the barrier too. The next call has to fail by itself.
    try:
        jax.effects_barrier()
    except Exception:
        pass


def check_compiled_refusals(step, checked, case):
    """A number below 1 where JAX does not know it: under number 0 a transition repeats the search's momentum."""
    start = {name: value(entry) for name, entry in case["start"].items()}

    def numbered(step):
        return lambda number: step(case["chain_key"], number, *(start[name] for name in STATE), start["step_size"],
                                   start["inverse_mass"], start["control"])

    one, collected = numbered(step), numbered(checked)
    # The two maps are of one form for each mode of the checks (`rkm_checks`).
    for call in (jax.jit(one), compiled(collected)):
        equal(settled(lambda: call(jnp.asarray(1)))["transition"], 2)
        for number in (0, -3):
            fails(lambda: call(jnp.asarray(number)), "counts a chain's transitions from 1")
    for batch_of in (jax.vmap(one), jax.jit(jax.vmap(one)), compiled(lanes(collected))):
        assert settled(lambda: batch_of(jnp.arange(1, 4)))["transition"].tolist() == [2, 3, 4]
        # Python counts from 0: the first chain alone has a wrong number.
        fails(lambda: batch_of(jnp.arange(3)), "counts a chain's transitions from 1")


def check_transitions(case, directory):
    step, checked = (bind_nuts(load(directory, name), max_depth=case["max_depth"])
                     for name in (case["name"], case["name"] + "_checked"))
    jitted = jax.jit(step)
    done, wrong = chain(jitted, case, 1e-9)
    assert not wrong, f"{case['name']}: transition {done} differs from Julia's in {wrong}"
    check_refusals(step, case)
    check_compiled_refusals(step, checked, case)
    print(f"{case['name']}: {done} transitions in JAX agree with Julia. The step was compiled "
          f"{jitted._cache_size()} times, with a Python integer as the first number")


def check_segment(case, directory):
    module = load(directory, case["name"])
    start = {name: value(entry) for name, entry in case["inputs"].items()}
    prepared = module.prepare_data(*(int(start[name]) for name in module.DATA))
    step = jax.jit(lambda *args: module.transition(*args, **prepared))

    def play(now):
        (result,) = step(*(now[name] for name in module.INPUTS))
        return by_name(result, case["fields"])

    now, count = start, int(start["n_transitions"])
    for part, expected in enumerate(case["expected"], start=1):
        out = play(now)
        wrong = differences(out, expected, 1e-9)
        assert not wrong, f"segment {part} differs from Julia's in {wrong}"
        equal(out["first_transition"], part * count + 1, err_msg=f"segment {part}")
        now = {**now, "position0": out["position"], "number": out["first_transition"],
               **{name: out[name] for name in ("logdensity", "gradient", "step_size", "adaptation")}}
    fails(lambda: play({**start, "number": np.int64(0)}), "counts a chain's transitions from 1")
    print(f"segment: {len(case['expected'])} segments of {count} transitions agree with Julia")


def check_search(case, directory):
    module = load(directory, case["name"])
    out = jax.jit(module.transition)(*(value(case["inputs"][name]) for name in module.INPUTS))
    wrong = differences(dict(zip(module.OUTPUTS, out, strict=True)), case["expected"], 1e-9)
    assert not wrong, f"the search differs from Julia's in {wrong}"
    print("search: the step size and the momentum of number 0 agree with Julia")


def batch(case, kind, directory):
    """One leapfrog step of every chain at once, and the chains' first state."""
    module, fields = load(directory, case[kind]["name"]), case[kind]["fields"]
    assert module.DATA == ("max_depth",), module.DATA
    prepared = module.prepare_data(case["max_depth"])
    step = lanes(lambda *args: module.transition(*args, **prepared))
    chains = [{name: value(chain[name]) for name in module.INPUTS} for chain in case[kind]["lanes"]]
    state = jax.tree.map(lambda *values: np.stack(values), *chains)

    def advance(state):
        (result,) = step(*(state[name] for name in module.INPUTS))
        out = by_name(result, fields)
        if "transition" in out:
            number = out["transition"]
        else:
            # A caller with tapes counts their columns itself. The last is followed by the first.
            number = (state["number"] - 1 + out["done"]) % state["draws"][0].shape[-1] + 1
        return {**state, "number": number, "tree": out["tree"], "position0": out["position"],
                "logdensity": out["logdensity"], "gradient": out["gradient"]}, out

    return compiled(advance), state


def check_batch(case, directory):
    advance, state = batch(case, "stream", directory)
    expected = case["expected"]
    chains, count = len(expected), len(expected[0])
    done, rounds = [0] * chains, 0
    while min(done) < count:
        state, out = advance(state)
        rounds += 1
        assert rounds <= count * 2 ** case["max_depth"], f"no end after {rounds} rounds: {done}"
        for i in range(chains):
            assert np.shape(out["done"][i]) == (), np.shape(out["done"][i])
            ended = bool(out["done"][i])
            if ended and done[i] < count:
                wrong = differences({name: out[name][i] for name in expected[i][done[i]]}, expected[i][done[i]], 1e-9)
                assert not wrong, f"chain {i}: transition {done[i] + 1} differs from Julia's in {wrong}"
            done[i] += ended
            # The count stays while a tree grows and moves on by one with it.
            equal(out["transition"][i], case["first"][i] + done[i], err_msg=f"chain {i}")
    print(f"batch: {chains} chains agree with Julia in {rounds} rounds, transitions done: {done}")


def report_times(case, directory, chains=1024, rounds=50, repeats=5):
    """The time of a round of many chains, with a stream and with tapes that are there already."""
    programs, times = {}, {}
    for kind in ("stream", "tapes"):
        advance, state = batch(case, kind, directory)
        copies = chains // len(case[kind]["lanes"])
        state = jax.tree.map(lambda x: jnp.asarray(np.repeat(x, copies, axis=0)), state)
        jax.block_until_ready(advance(state))   # compiles
        programs[kind], times[kind] = (advance, state), []
    for _ in range(repeats):
        for kind, (advance, state) in programs.items():
            begun = time.perf_counter()
            for _ in range(rounds):
                state, _ = advance(state)
            jax.block_until_ready(state)
            times[kind].append((time.perf_counter() - begun) / rounds * 1e6)
    stream, tapes = min(times["stream"]), min(times["tapes"])
    print(f"a round of {chains} chains, the least of {repeats} means: {stream:.0f} us with a stream, "
          f"{tapes:.0f} us with tapes ({stream / tapes:.2f} times)")


def report_single(case, directory):
    """What a ``Float32`` module does in JAX's 64-bit mode."""
    try:
        step = jax.jit(bind_nuts(load(directory, case["name"]), max_depth=case["max_depth"]))
        done, wrong = chain(step, case, 1e-3)
        answer = {"outcome": "differs" if wrong else "agrees",
                  "words": f"transition {done} differs in {wrong}" if wrong else f"{done} transitions"}
    except Exception as error:  # any refusal is an answer here
        answer = {"outcome": "refused", "words": f"{type(error).__name__}: {error}"[:800]}
    (directory / "single.json").write_text(json.dumps(answer))


def main(directory):
    directory = Path(directory)
    cases = json.loads((directory / "cases.json").read_text())
    for case in cases["transitions"]:
        check_transitions(case, directory)
    check_segment(cases["segment"], directory)
    check_search(cases["search"], directory)
    check_batch(cases["batch"], directory)
    report_times(cases["batch"], directory)
    if cases["single"] is not None:
        report_single(cases["single"], directory)


if __name__ == "__main__":
    main(sys.argv[1])
