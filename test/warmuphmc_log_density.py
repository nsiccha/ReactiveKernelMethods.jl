"""Warm-up modules with a log density inside, given the data of a fit with ``bind(data=module.prepare_data(data))``.

Usage: python test/warmuphmc_log_density.py <directory written by test/warmuphmc_log_density.jl,
test/warmuphmc_hsgp_frame.jl or test/warmuphmc_transport.jl>

The files of the directory say what is checked:

- ``density.py`` against ``black_box.py``, its twin with a bound target. For each of two datasets of different length
  both start from the state that ``rkm_warmuphmc.warmuphmc_state`` builds and run three rounds.
- ``interpreted.py`` against the values of Julia's interpreter, for each dataset in turn: a density in a centring frame,
  or the dense warm-up, by its rounds and by a whole fit.
- ``shared_diagonal.py`` and ``shared_dense.py``, written with ``:checkify``: under a map over chains that share the data,
  no array has an axis for the chains beside those of the data.
- ``counts.py``, which refuses data of another kind than its own.
- ``running.py``, whose ``prepare_data`` computes integers from the data.
- ``grouped.py``, a quorum method that was built without an example of its data, which two of its programs read.
- ``centring_raise.py`` and ``centring_checkify.py``, whose target is bound: a change of centring that is accepted and
  one that is rejected, against the interpreter's values, with the calls of the target counted.

Keys, counts and flags must be equal, and floating-point values agree to a scaled deviation of 1e-7.
Put RKM's ``python`` directory on PYTHONPATH.
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import json
from collections import namedtuple
from decimal import Decimal
from itertools import groupby, permutations
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

import rkm_checks
from rkm_jax import load_module
from rkm_state import quorum_thresholds
from rkm_warmuphmc import warmuphmc_state


def posterior(q, control, observed):
    x, y = (observed["x"], observed["y"]) if isinstance(observed, dict) else observed
    residual = y - jnp.mean(y) - x @ q
    return -(residual @ residual + q @ q) / 2, x.T @ residual - q


def start(module, spec):
    return warmuphmc_state(module, spec, key=17, position=[0.3, -0.4, 0.2],
                           inverse_mass=[0.5, 1.0, 1.5], dtype=jnp.float64)


def rounds(run, state):
    for _ in range(3):
        state = run(state)
    return state


def compare(names, got, want):
    for name, a, b in zip(names, got, want, strict=True):
        for g, w in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
            g, w = np.asarray(g), np.asarray(w)
            assert g.dtype == w.dtype and g.shape == w.shape, name
            if g.dtype.kind == "f":
                scale = np.maximum(np.abs(np.where(np.isfinite(w), w, 1.0)), 1.0)
                np.testing.assert_allclose(g / scale, w / scale, rtol=0, atol=1e-7, err_msg=name)
            else:
                np.testing.assert_array_equal(g, w, err_msg=name)


def refused(words, function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except ValueError as error:
        assert words in str(error), error
    else:
        raise AssertionError(f"nothing was refused: {words}")


def interpreted(directory):
    """The interpreter's values before a move and some rounds become those after them."""
    module = load_module(directory / "interpreted.py")
    assert module.TARGET_BINDING is None
    for case in json.loads((directory / "interpreted.json").read_text()):
        (interpreted_fit if "thresholds" in case else interpreted_rounds)(module, case)


def written(module, chain, key=None):
    """The state of a chain that Julia wrote, which holds no key: a chain that draws is given one."""
    return warmuphmc_state(module, chain["spec"], key=key, position=chain["position"],
                           inverse_mass=chain["inverse_mass"], dtype=jnp.float64)


def interpreted_fit(module, case):
    def batch(chains):
        return jax.tree.map(lambda *values: jnp.stack(values), *[written(module, chain) for chain in chains])

    fit = module.bind(data=module.prepare_data(case["data"]))
    # `run_quorum` with a limit, so that a fit without an end fails here.
    quorum = jax.jit(fit.begin_quorum)(batch(case["start"]), case["min_completed"], np.asarray(case["thresholds"]))
    quorum = jax.jit(fit.advance_quorum)(quorum, case["rounds"])
    assert bool(quorum.finished) and int(quorum.rounds) == case["rounds"]
    compare(module.QUANTITIES[:-1], quorum.states[0], batch(case["stop"])[0])
    print(f"a fit of {len(case['start'])} chains ends at the interpreter's values after {case['rounds']} rounds")


def interpreted_rounds(module, case):
    fit = module.bind(data=module.prepare_data(case["data"]))
    state = written(module, case["start"])
    if case["move"]:
        carried = module.QUANTITIES[:-1]
        assert bool(state[0][module.BETWEEN_WHEN]), "the chain has chosen no new frame"
        moved = jax.jit(fit.between)(state)
        control = carried.index("control")
        assert not np.array_equal(moved[0][control], state[0][control])
        state = moved
    run = jax.jit(fit.run)
    for _ in range(case["rounds"]):
        state = run(state)
    compare(module.QUANTITIES[:-1], state[0], written(module, case["stop"])[0])
    print(f"{len(state[0])} carried values are the interpreter's after {case['rounds']} rounds")


def one_cell(y, sigma):
    """`_one_cell_sampler` of test/warmuphmc_targets.jl: the density of the one-cell funnel in the sampler's frame."""
    def density(q, control):
        c = control[0]
        z = (q[0] - c * q[1]) * jnp.exp(-c * q[2])
        residual = y - q[1] - jnp.exp(q[2]) * z
        return -(z**2 + q[1]**2 + q[2]**2) / 2 - residual**2 / (2 * sigma**2) - c * q[2]
    return jax.value_and_grad(density)


def centring(directory):
    """The step between rounds calls the target once, and a batch takes it only where one of its chains asks for it."""
    case = json.loads((directory / "centring.json").read_text())
    value_and_gradient = one_cell(case["y"], case["sigma"])
    asked = []

    def target(q, control):
        jax.debug.callback(asked.append, q[0])
        return value_and_gradient(q, control)

    def calls(function, *args):
        asked.clear()
        result = jax.block_until_ready(function(*args))
        jax.effects_barrier()
        return result, len(asked)

    for mode in ("raise", "checkify"):
        module = load_module(directory / f"centring_{mode}.py")
        checks, fit = rkm_checks.Checks.of(module), module.bind(value_and_gradient=target)
        between = checks.compiled(fit.between)
        for move in case["moves"]:
            moved, n = calls(between, written(module, move["start"]))
            assert n == 1, (mode, move["accepted"], n)
            compare(module.QUANTITIES[:-1], moved[0], written(module, move["stop"])[0])

    # `round_quorum` of a warm-up runs in the default mode alone (`jax_source`). A chain that is to move evaluates
    # nothing in its round, so what a round calls beside its chains' own evaluations is the step's.
    module = load_module(directory / "centring_raise.py")
    # The chains of a round draw, so they have a key: a raw one, which `compare` reads as it reads any other value.
    fit, chains, key = module.bind(value_and_gradient=target), 4, jax.random.PRNGKey(17)
    accepted, rejected = (written(module, move["start"], key) for move in case["moves"])
    quiet = written(module, case["quiet"], key)
    flag, evaluations = module.BETWEEN_WHEN, module.QUANTITIES.index("segment_evaluations")

    def step(state):
        return jax.lax.cond(state[0][flag], fit.between, lambda s: s, state)

    def each_chain(states, between):
        shared = states[0][evaluations][0]
        return jax.vmap(lambda s: between(fit.run(fit.WRITERS[evaluations](s, shared))))(states)
    alone, by_chain = (jax.jit(lambda states, f=f: each_chain(states, f)) for f in (lambda s: s, step))
    begin, advance = jax.jit(fit.begin_quorum), jax.jit(fit.round_quorum)
    for said, members in (("none", [quiet] * 4), ("one", [quiet, quiet, quiet, accepted]),
                          ("some", [accepted, quiet, rejected, quiet]), ("all", [accepted, rejected] * 2)):
        carry = begin(jax.tree.map(lambda *values: jnp.stack(values), *members), chains, quorum_thresholds())
        asks = np.asarray(carry.states[0][flag])
        assert np.array_equal(asks, [state is not quiet for state in members]), (said, asks)
        after, n = calls(advance, carry)
        _, own = calls(alone, carry.states)
        assert n - own == (chains if asks.any() else 0), (said, n, own)
        want = by_chain(carry.states)
        compare(module.QUANTITIES[:-1], after.states[0], want[0])
        np.testing.assert_array_equal(after.states[1], want[1])
        assert not np.any(np.asarray(after.states[0][flag])), said
    print("a change of centring calls the target once, and a round in which no chain changes it calls it no more")


def narrow(prepare, x, counts):
    """JAX without its 64-bit mode holds 64-bit numbers in 32 bits, and would change these without a word."""
    large = {"x": x, "counts": np.where(counts > 0, 3000000000, counts)}
    huge = {"x": np.where(x > 0, 1e300, x), "counts": counts}
    tiny = {"x": np.where(x > 0, 1e-300, x), "counts": counts}
    prepare(large), prepare(huge)
    jax.config.update("jax_enable_x64", False)
    try:
        prepare({"x": x, "counts": counts})
        prepare({"x": np.where(x > 0, np.inf, x), "counts": counts})
        prepare(tiny)
        for given, words in ((large, "`data.counts` holds 3000000000, which int32 does not hold"),
                             (huge, "`data.x` holds 1e+300, which float32 does not hold")):
            refused(words, prepare, given)
            refused("Without its 64-bit mode (`jax_enable_x64`)", prepare, given)
    finally:
        jax.config.update("jax_enable_x64", True)


def shared(directory):
    """The rows of the data stay one array for all chains. With ``jax.lax.cond`` in the same text each chain gets a copy."""
    chains, data = 5, json.loads((directory / "shared.json").read_text())
    position = jnp.array([0.3, -0.4, 0.2])
    copy = ["f64[" + ",".join(map(str, axes)) + "]" for axes in permutations((chains, *np.shape(data["x"])))]
    for label in ("diagonal", "dense"):
        text = (directory / f"shared_{label}.py").read_text()
        (directory / f"copying_{label}.py").write_text(text.replace("rkm_checks.guarded(", "jax.lax.cond("))
        spec = json.loads((directory / f"shared_{label}.json").read_text())
        for name, copies in ((f"shared_{label}", False), (f"copying_{label}", True)):
            module = load_module(directory / f"{name}.py")
            dense = "sampling_key" in module.QUANTITIES
            more = dict(sampling_key=18, logdensity=0.0, gradient=jnp.zeros(3)) if dense else {}
            state = warmuphmc_state(module, spec, key=17, position=position,
                                    inverse_mass=jnp.eye(3) if dense else jnp.ones(3), dtype=jnp.float64, **more)
            states = jax.tree.map(lambda leaf: jnp.stack([leaf] * chains), state)
            run = rkm_checks.compiled(lambda data, states: rkm_checks.lanes(module.bind(data=data).run)(states))
            program = str(jax.make_jaxpr(run.executable)(module.prepare_data(data), states))
            assert any(array in program for array in copy) == copies, (name, copies)
    print("the chains of a warm-up with a log density inside share the data")


def other_data(directory):
    """NumPy would cast each of these without a word, or read another entry."""
    module = load_module(directory / "counts.py")
    data = json.loads((directory / "counts.json").read_text())
    x, counts = np.asarray(data["x"]), np.asarray(data["counts"])
    assert x.dtype == np.float64 and counts.dtype.kind == "i"
    prepare = module.prepare_data
    swapped, named = namedtuple("Swapped", "counts x"), namedtuple("Named", "x counts")
    for given, words in (
            ({"x": x, "counts": [1.5, *data["counts"][1:]]}, "`data.counts` holds float64 values, and int64 values"),
            ({"x": x, "counts": counts.astype(float)}, "`data.counts` holds float64 values, and int64 values"),
            ({"x": x, "counts": counts > 0},
             "`data.counts` holds bool values, which `np.asarray(values, np.int64)` converts, and int64 values"),
            ({"x": np.ones_like(x, dtype=np.int64), "counts": counts},
             "`data.x` holds int64 values, which `np.asarray(values, np.float64)` converts, and float64 values"),
            ({"x": x, "counts": np.full(6, 2**63, dtype=np.uint64)},
             "`data.counts` holds 9223372036854775808, which int64 does not hold"),
            ({"x": x[:, 0], "counts": counts}, "`data.x` has 1 axis, and 2 axes"),
            ({"x": x, "counts": 1}, "`data.counts` has 0 axes, and 1 axis"),
            ({"x": x}, "`data` has the fields (x), and (x, counts)"),
            ({"x": x, "y": counts}, "`data` has the fields (x, y), and (x, counts)"),
            ({"x": x, "counts": counts, "weights": x}, "`data` has the fields (x, counts, weights), and (x, counts)"),
            (swapped(counts, x), "`data` has the fields (counts, x), and (x, counts)"),
            ((x,), "`data` is of type tuple with 1 entry, and a record of (x, counts)"),
            (x, "`data` is of type ndarray with 6 entries, and a record of (x, counts)"),
    ):
        refused(words, prepare, given)
        refused("the data that the method was built with", prepare, given)
    # The same kinds in another width, in lists, in another order and by position are the same data. A list without
    # entries has no kind.
    want = prepare({"x": x, "counts": counts})
    for given in ({"counts": counts.astype(np.uint8), "x": x}, data, (x, counts), named(x, counts)):
        got = prepare(given)
        assert jax.tree.structure(got) == jax.tree.structure(want)
        assert jax.tree.all(jax.tree.map(np.array_equal, got, want))
    prepare({"x": np.zeros((0, 3)), "counts": []})
    narrow(prepare, x, counts)
    # What `prepare_data` did not return is no data for `bind`.
    for raw in ({"x": x, "counts": counts}, (x, counts), want["round"]):
        refused("`bind(data=prepare_data(data))`", module.bind, data=raw)
    print("data of another kind are refused by the name of their entry")


def computed(directory):
    """Integers that ``prepare_data`` computes are asked as those that it is given: here a running sum."""
    module = load_module(directory / "running.py")
    data = {"x": np.ones((3, 3)), "counts": np.full(3, 2000000000)}
    module.prepare_data(data)
    jax.config.update("jax_enable_x64", False)
    try:
        module.prepare_data({**data, "counts": np.arange(3)})
        refused("holds 4000000000, which int32 does not hold. Without its 64-bit mode", module.prepare_data, data)
    finally:
        jax.config.update("jax_enable_x64", True)


def grouped(directory):
    """Rows that can be read only once reach every program of a module, and each entry is asked for its cast."""
    module = load_module(directory / "grouped.py")
    rows = [[1, 2], [3]]
    want = module.prepare_data(rows)
    for once in (iter(rows), (row for row in rows), map(tuple, rows)):
        got = module.prepare_data(once)
        assert jax.tree.structure(got) == jax.tree.structure(want)
        assert jax.tree.all(jax.tree.map(np.array_equal, got, want))
    state = module.bind(data=want).run(module.initialize(clock=0, verdict=np.zeros(4)))
    assert int(state[0][0]) == 2, state
    refused("`rows[1]` holds 2.5, which int64 does not hold", module.prepare_data, iter([[1], [2.5]]))


def check_alone(directory):
    """The forms of data that no module here reads: rows of their own lengths, a tuple, records, text and a struct."""
    scope = {}
    exec((directory / "check.py").read_text(), scope)
    good = {"rows": [[1.0], [2.0, 3.0]], "pair": (1, [True]), "records": [{"a": 1.0, "b": 2}], "label": "a",
            "span": (0.5, 2), "spans": [(0.5, 2)], "recorded": ([[1, 2]],), "groups": [[[1, 2], [3]], [[4]]],
            "words": [["a", "b"], ["c"]]}

    def check(**changed):
        scope["_check_data"]("data", {**good, **changed}, scope["KIND"])

    check()
    check(rows=[], records=[], label=None, span=namedtuple("Span", "start count")(0.5, 2))
    for words, changed in (
            ("`data.rows[1]` holds int64 values, which `np.asarray(values, np.float64)` converts, and float64 values",
             {"rows": [[1.0], [2]]}),
            ("`data.rows` is of type float, and a list of rows", {"rows": 1.0}),
            ("`data.pair` is of type tuple with 1 entry, and a tuple of 2 entries", {"pair": (1,)}),
            ("`data.pair[1]` holds int64 values, and bool values", {"pair": (1, [1])}),
            ("`data.records[0].b` holds float64 values, and int64 values", {"records": [{"a": 1.0, "b": 2.5}]}),
            # ReactiveKernels reads the fields of a struct by their places, so a dictionary is none.
            ("`data.span.count` holds float64 values, and int64 values", {"span": (0.5, 2.5)}),
            ("`data.span` has the fields (count, start), and (start, count)",
             {"span": namedtuple("Span", "count start")(2, 0.5)}),
            ("`data.span` is of type dict with 2 entries, and a tuple of (start, count)",
             {"span": {"start": 0.5, "count": 2}}),
            ("`data.span` is of type float, and a tuple of (start, count)", {"span": 0.5}),
            ("`data.spans[0].count` holds float64 values, and int64 values", {"spans": [(0.5, 2.5)]}),
            ("`data.recorded.values` holds float64 values, and int64 values", {"recorded": ([1.5],)}),
            ("`data.groups[0][1]` holds float64 values, and int64 values", {"groups": [[[1], [2.5]]]}),
    ):
        refused(words, check, **changed)
    refused("`data` is of type dict_values, and a record of (rows, pair,", lambda: scope["_check_data"](
        "data", good.values(), scope["KIND"]))

    # Rows that can be read only once are read once, and each when it is reached: the next group of `groupby` ends the
    # one before, and a reader of a file may fill one row anew. What the check returns has them in lists, and the rest
    # as it was.
    def filled(row, entries):
        for entry in entries:
            row.clear()
            (row.extend if isinstance(row, list) else row.update)(entry)
            yield row

    def given():
        groups = groupby([[1, 2], [3], [4]], key=lambda row: row[0] < 4)
        words = groupby("abc", key=lambda word: word < "c")
        return {**good, "rows": filled([], good["rows"]), "spans": zip([0.5, 1.5], [2, 3]),
                "records": filled({}, [{"a": 1.0, "b": 2}, {"a": 0.5, "b": 3}]),
                "groups": (group for _, group in groups), "words": (group for _, group in words)}

    def buffered():
        buffer = np.zeros(2)
        for i in range(2):
            buffer[:] = i
            yield buffer

    for strict in (True, False):
        def kept(value):
            return scope["_check_data"]("data", value, scope["KIND"], strict)

        assert kept(good) is good
        for got in (kept(given()), dict(zip(good, kept(tuple(given().values()))))):
            assert got["rows"] == good["rows"] and got["spans"] == [(0.5, 2), (1.5, 3)]
            assert got["records"] == [*good["records"], {"a": 0.5, "b": 3}]
            assert got["groups"] == good["groups"] and got["words"] == good["words"]
            assert all(got[name] is good[name] for name in ("pair", "label", "span", "recorded"))
        # A named tuple keeps its names, by which the next one who reads it is asked for their order.
        assert kept(namedtuple("Given", good)(**given()))._fields == tuple(good)
        assert [row.tolist() for row in kept({**good, "rows": buffered()})["rows"]] == [[0.0, 0.0], [1.0, 1.0]]
        assert kept({**good, "label": iter("ab")})["label"] == ["a", "b"]
    refused("`data.rows[1]` holds int64 values", check, rows=iter([[1.0], [2]]))

    # The module of a plain method refuses only what a cast changes.
    def cast(**changed):
        scope["_check_data"]("data", {**good, **changed}, scope["KIND"], strict=False)

    cast(rows=[[1], [2, 3]], pair=np.array([2, 1]), records=[{"a": 1, "b": 2.0}], span=(1, 2.0), recorded=([1.0],),
         label=1, extra=1)
    cast(pair=(1, [1, 0]), rows=1.0, records=None, span={"start": 0.5}, recorded=())
    cast(pair=(1, np.array([1, False], dtype=object)), recorded=(np.array([1, 2.0, Decimal(3)], dtype=object),))
    # It reads a record that is no dictionary by the places of its entries, whatever gives them.
    for form in (dict.values, lambda record: iter(record.values()), lambda record: np.array([*record.values()])):
        cast(records=[form({"a": 1.0, "b": 2.0})])
        refused("`data.records[0].b` holds 2.5, which int64 does not hold", cast, records=[form({"a": 1.0, "b": 2.5})])
    assert scope["_check_data"]("data", iter(good.values()), scope["KIND"], strict=False) == tuple(good.values())
    for words, changed in (
            ("`data.recorded.values` holds 1.5, which int64 does not hold", {"recorded": ([2, 1.5],)}),
            ("`data.recorded.values` holds nan, which int64 does not hold", {"recorded": ([np.nan],)}),
            ("`data.pair[1]` holds 2, which bool does not hold", {"pair": (1, [0, 2])}),
            # A column of mixed types is an array of Python objects. NumPy makes `True` of every text but the empty one.
            ("`data.recorded.values` holds 1.5, which int64 does not hold. Give integers there",
             {"recorded": (np.array([2, 1.5], dtype=object),)}),
            ("`data.recorded.values` holds 1.5, which int64 does not hold", {"recorded": ([Decimal("1.5")],)}),
            ("`data.pair[1]` holds None, which bool does not hold", {"pair": (1, [True, None])}),
            ("`data.pair[1]` holds 'False', which bool does not hold", {"pair": (1, ["False"])}),
            ("`data.records[0].b` holds 2.5, which int64 does not hold", {"records": [{"a": 1, "b": 2.5}]}),
            ("`data.span.count` holds 2.5, which int64 does not hold", {"span": (1, 2.5)}),
            ("`data.rows[1]` holds 1j, which float64 does not hold", {"rows": [[1.0], np.array([1j])]}),
            ("`data.span` has the fields (count, start), and (start, count)",
             {"span": namedtuple("Span", "count start")(2, 0.5)}),
    ):
        refused(words, cast, **changed)

    # A module in single precision holds these numbers as `Float32`, also in JAX's 64-bit mode. What it rounds is taken,
    # and a number that is too small for it is zero, as the tail of a table is. A finite number stays finite.
    for strict in (True, False):
        def single(x):
            scope["_check_data"]("data", {"x": x, "counts": [3000000000]}, scope["SINGLE"], strict)

        single([[1.5, 0.1, 0.0, 1e-40, 1.4e-49, 1e-300, np.inf, np.nan]])
        for value in (1e300, -1e300):
            refused(f"`data.x` holds {value}, which float32 does not hold. This module holds float64 values as "
                    "float32: build it with `float_type=Float64`, or scale the data", single, [[1.5, value]])
    refused("`d` holds 1e+300, which float32 does not hold. Declare the entry in double precision, or scale the data",
            lambda: scope["_check_data"]("d", 1e300, ("numbers", "float32", 0), strict=False))

    # What `prepare_data` computed is asked, too, as far as JAX holds it in 32 bits.
    handed = scope["_check_handed"]
    whole, large = ({"total": {"passed": value}} for value in (np.array([2000000000, 4000000000]), 1e300))
    assert handed(whole) is whole and handed(large) is large
    jax.config.update("jax_enable_x64", False)
    try:
        handed({"total": {"passed": np.array([2000000000, 1]), "table": np.array([1e-300, 1.5, np.inf])}})
        refused("`total.passed` holds 4000000000, which int32 does not hold. Without its 64-bit mode", handed, whole)
        refused("`total.passed` holds 1e+300, which float32 does not hold. Without its 64-bit mode", handed, large)
    finally:
        jax.config.update("jax_enable_x64", True)


def two_fits(directory):
    spec, datasets = (json.loads((directory / f"{name}.json").read_text()) for name in ("spec", "data"))
    datasets = [{name: np.asarray(value) for name, value in data.items()} for data in datasets]
    density, black_box = (load_module(directory / f"{name}.py") for name in ("density", "black_box"))
    assert density.DATA == black_box.DATA == ("data",)
    assert density.TARGET_BINDING is None
    assert density.QUANTITIES == black_box.QUANTITIES
    carried = density.QUANTITIES[:-1]

    # The data of a fit can also be an argument of the caller's own compiled function.
    argument = jax.jit(lambda state, prepared: density.bind(data=prepared).run(state))
    ends = []
    for data in datasets:
        prepared = density.prepare_data(data)
        own = density.bind(data=prepared)
        bound = black_box.bind(value_and_gradient=posterior, data=black_box.prepare_data(data))
        got = rounds(jax.jit(own.run), start(own, spec))
        want = rounds(jax.jit(bound.run), start(bound, spec))
        assert int(want[0][carried.index("transitions")]) > 5
        compare(carried, got[0], want[0])
        compare(("summary",), (own.summary(got),), (bound.summary(want),))
        compare(carried, rounds(lambda state: argument(state, prepared), start(density, spec))[0], got[0])
        ends.append(np.asarray(got[0][carried.index("position")]))
    assert not np.allclose(*ends)

    # A module without its data says what to do.
    for module in (density, black_box.bind(value_and_gradient=posterior)):
        try:
            module.run(start(module, spec))
        except ValueError as error:
            assert "bind(data=prepare_data(data))" in str(error), error
        else:
            raise AssertionError("a round ran without its data")

    # The data are bound under `data`, and another name for them is refused with that name.
    try:
        density.bind(dataset=density.prepare_data(datasets[0]))
    except TypeError as error:
        message = str(error)
        assert message.startswith("bind() got 'dataset', which this module does not take. It takes "), message
        assert "'data'" in message.split("It takes ")[1], message
    else:
        raise AssertionError("bind took data under a name that the module does not ask for")
    print(f"{len(carried)} carried values agree after three rounds for {len(datasets)} datasets")


def main(directory):
    directory = Path(directory)
    checks = {"density.py": two_fits, "interpreted.py": interpreted, "shared.json": shared, "counts.py": other_data,
              "running.py": computed, "grouped.py": grouped, "check.py": check_alone, "centring_raise.py": centring}
    present = [check for name, check in checks.items() if (directory / name).exists()]
    assert present, f"{directory} holds no module"
    for check in present:
        check(directory)


if __name__ == "__main__":
    main(sys.argv[1])
